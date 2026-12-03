"""COLMAP's ALIKED + LightGlue matching, run in batches on the GPU.

COLMAP 4 matches ALIKED features with LightGlue through ONNX Runtime, one image pair per call. With the
few hundred features a masked object frame has, every call is mostly overhead: 44,850 pairs of 300 views
took 7.6 minutes with the GPU 30-38 % busy at 65 W (measured 2026-12-03, RTX 5080, COLMAP 4.2.1). This
module runs the same network with the same weights (read from the ONNX file COLMAP itself downloaded) on
many pairs at once, padding each batch and masking the padding out of every attention and of the final
assignment, so each pair is computed exactly as if it were alone. It writes the raw matches into COLMAP's
database; COLMAP's own geometric verification and mapper then run unchanged.

The network (cvg/LightGlue, Apache-2.0, as exported by COLMAP: 9 layers, no early stop, no pruning):
input projection 128 -> 256, rotary encoding of normalised keypoints, per layer a self block and a
bidirectional cross block (4 heads), then the final assignment: double log-softmax of the similarity plus
the log matchability of both points, mutual nearest neighbours with exp(score) > ``min_score``.
"""

from __future__ import annotations

import math
import sqlite3
import time
from pathlib import Path

import numpy as np

PAIR_BASE = 2147483647            # COLMAP pair id = id1 * PAIR_BASE + id2 with id1 < id2
DIM, HEADS, LAYERS = 256, 4, 9


# --- weights -----------------------------------------------------------------------------------------------


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = value = 0
    while True:
        b = buf[i]
        i += 1
        value |= (b & 0x7F) << shift
        if b < 0x80:
            return value, i
        shift += 7


def _fields(buf: bytes):
    """(field number, wire type, value) of one protobuf message; length-delimited values are bytes."""
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 1:
            value, i = buf[i:i + 8], i + 8
        elif wire == 2:
            size, i = _varint(buf, i)
            value, i = buf[i:i + size], i + size
        elif wire == 5:
            value, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield field, wire, value


def _tensor(buf: bytes) -> tuple[str, np.ndarray]:
    dims, name, raw, floats, dtype = [], "", None, None, 1
    for field, wire, value in _fields(buf):
        if field == 1:                                   # dims: packed or one varint each
            if wire == 2:
                j = 0
                while j < len(value):
                    d, j = _varint(value, j)
                    dims.append(d)
            else:
                dims.append(value)
        elif field == 2:
            dtype = value
        elif field == 8:
            name = value.decode()
        elif field == 9:
            raw = value
        elif field == 4 and wire == 2:
            floats = value
    if dtype != 1:
        raise ValueError(f"initializer {name} is not float32")
    data = raw if raw is not None else floats
    return name, np.frombuffer(data, "<f4").reshape(dims).copy()


def read_onnx_weights(path: Path) -> dict[str, np.ndarray]:
    """LightGlue's parameters under their torch names (Linear weights as [out, in]) from COLMAP's ONNX export.

    Biases and norms keep their names in the export; the matrices are anonymous (``onnx::MatMul_n``, some
    behind Identity nodes), so they are named by the MatMul node that uses them."""
    model = Path(path).read_bytes()
    graph = next(v for f, w, v in _fields(model) if f == 7)
    inits, nodes = {}, []
    for field, _, value in _fields(graph):
        if field == 5:
            name, array = _tensor(value)
            inits[name] = array
        elif field == 1:
            node = {"input": [], "output": [], "name": "", "op": ""}
            for f, _, v in _fields(value):
                if f == 1:
                    node["input"].append(v.decode())
                elif f == 2:
                    node["output"].append(v.decode())
                elif f == 3:
                    node["name"] = v.decode()
                elif f == 4:
                    node["op"] = v.decode()
            nodes.append(node)
    alias = {n["output"][0]: n["input"][0] for n in nodes if n["op"] == "Identity"}
    weights = {k: v for k, v in inits.items() if not k.startswith("onnx::")}
    for node in nodes:
        if node["op"] != "MatMul" or len(node["input"]) < 2:
            continue
        source = alias.get(node["input"][1], node["input"][1])
        if source not in inits:
            continue
        module = node["name"].strip("/").rsplit("/", 1)[0]          # "/transformers.0/self_attn/Wqkv_1/MatMul"
        parts = module.split("/")
        parts[-1] = parts[-1][:-2] if parts[-1].endswith("_1") else parts[-1]
        if parts[0] in ("input_proj_1",):
            parts[0] = "input_proj"
        if len(parts) >= 3 and parts[-2] == "ffn":                   # ".../ffn/ffn.0" -> "...ffn.0"
            parts = parts[:-2] + [parts[-1]]
        key = ".".join(parts) + ".weight"
        weights[key] = inits[source].T.copy()
    return weights


# --- network -------------------------------------------------------------------------------------------------


def expected_shapes() -> dict[str, tuple]:
    """Every parameter of the network and its shape: a different export (another COLMAP release) is refused rather
    than mapped wrongly."""
    D, shapes = DIM, {"input_proj.weight": (DIM, 128), "input_proj.bias": (DIM,), "posenc.Wr.weight": (DIM // HEADS // 2, 2)}
    for i in range(LAYERS):
        t = f"transformers.{i}"
        for name, (out, inp) in {"self_attn.Wqkv": (3 * D, D), "self_attn.out_proj": (D, D), "cross_attn.to_qk": (D, D),
                                 "cross_attn.to_v": (D, D), "cross_attn.to_out": (D, D),
                                 "self_attn.ffn.0": (2 * D, 2 * D), "self_attn.ffn.3": (D, 2 * D),
                                 "cross_attn.ffn.0": (2 * D, 2 * D), "cross_attn.ffn.3": (D, 2 * D)}.items():
            shapes[f"{t}.{name}.weight"], shapes[f"{t}.{name}.bias"] = (out, inp), (out,)
        for block in ("self_attn", "cross_attn"):
            shapes[f"{t}.{block}.ffn.1.weight"] = shapes[f"{t}.{block}.ffn.1.bias"] = (2 * D,)
    last = f"log_assignment.{LAYERS - 1}"
    shapes |= {f"{last}.final_proj.weight": (D, D), f"{last}.final_proj.bias": (D,),
               f"{last}.matchability.weight": (1, D), f"{last}.matchability.bias": (1,)}
    return shapes


def _build(weights: dict[str, np.ndarray], device):
    import torch

    expected = expected_shapes()
    found = {k: tuple(v.shape) for k, v in weights.items()}
    if found != expected:
        missing, extra = sorted(set(expected) - set(found)), sorted(set(found) - set(expected))
        wrong = sorted(k for k in set(found) & set(expected) if found[k] != expected[k])
        raise ValueError(f"not the LightGlue network this matcher implements (missing {missing[:3]}, "
                         f"unexpected {extra[:3]}, other shapes {wrong[:3]})")
    from torch import nn
    import torch.nn.functional as F

    def linear(name, bias=True):
        w = weights[f"{name}.weight"]
        layer = nn.Linear(w.shape[1], w.shape[0], bias=bias)
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(w))
            if bias:
                layer.bias.copy_(torch.from_numpy(weights[f"{name}.bias"]))
        return layer

    def ffn(name):
        norm = nn.LayerNorm(2 * DIM, elementwise_affine=True)
        with torch.no_grad():
            norm.weight.copy_(torch.from_numpy(weights[f"{name}.ffn.1.weight"]))
            norm.bias.copy_(torch.from_numpy(weights[f"{name}.ffn.1.bias"]))
        return nn.Sequential(linear(f"{name}.ffn.0"), norm, nn.GELU(), linear(f"{name}.ffn.3"))

    from torch.nn.attention import SDPBackend, sdpa_kernel

    # PyTorch picks its slow reference attention for these strided fp32 inputs; the memory-efficient kernel gives
    # the same result 2.7 times faster (measured 2026-12-03). The reference stays as fallback (CPU, other GPUs).
    backends = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

    def attend(q, k, v, key_mask):
        with sdpa_kernel(backends):
            return F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(), attn_mask=key_mask)

    def rotate_half(x):
        x = x.unflatten(-1, (-1, 2))
        x1, x2 = x.unbind(dim=-1)
        return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_proj = linear("input_proj")
            self.Wr = linear("posenc.Wr", bias=False)
            self.self_qkv = nn.ModuleList(linear(f"transformers.{i}.self_attn.Wqkv") for i in range(LAYERS))
            self.self_out = nn.ModuleList(linear(f"transformers.{i}.self_attn.out_proj") for i in range(LAYERS))
            self.self_ffn = nn.ModuleList(ffn(f"transformers.{i}.self_attn") for i in range(LAYERS))
            self.cross_qk = nn.ModuleList(linear(f"transformers.{i}.cross_attn.to_qk") for i in range(LAYERS))
            self.cross_v = nn.ModuleList(linear(f"transformers.{i}.cross_attn.to_v") for i in range(LAYERS))
            self.cross_out = nn.ModuleList(linear(f"transformers.{i}.cross_attn.to_out") for i in range(LAYERS))
            self.cross_ffn = nn.ModuleList(ffn(f"transformers.{i}.cross_attn") for i in range(LAYERS))
            self.final_proj = linear(f"log_assignment.{LAYERS - 1}.final_proj")
            self.matchability = linear(f"log_assignment.{LAYERS - 1}.matchability")

        def encode(self, kpts, size):
            """Normalised keypoints -> rotary (cos, sin), each [B, 1, N, 64]."""
            size = size.to(kpts.dtype)
            shift = size / 2
            scale = size.max(-1).values / 2
            norm = (kpts - shift[:, None, :]) / scale[:, None, None]
            projected = self.Wr(norm)
            cos, sin = torch.cos(projected), torch.sin(projected)
            return (cos.repeat_interleave(2, dim=-1).unsqueeze(1), sin.repeat_interleave(2, dim=-1).unsqueeze(1))

        def self_block(self, i, x, enc, key_mask):
            qkv = self.self_qkv[i](x).unflatten(-1, (HEADS, -1, 3)).transpose(1, 2)
            q, k, v = qkv[..., 0], qkv[..., 1], qkv[..., 2]
            q = q * enc[0] + rotate_half(q) * enc[1]
            k = k * enc[0] + rotate_half(k) * enc[1]
            context = attend(q, k, v, key_mask)
            message = self.self_out[i](context.transpose(1, 2).flatten(start_dim=-2))
            return x + self.self_ffn[i](torch.cat([x, message], -1))

        def cross_block(self, i, x0, x1, mask0, mask1):
            def heads(t):
                return t.unflatten(-1, (HEADS, -1)).transpose(1, 2)

            qk0, qk1 = heads(self.cross_qk[i](x0)), heads(self.cross_qk[i](x1))
            v0, v1 = heads(self.cross_v[i](x0)), heads(self.cross_v[i](x1))
            # Both directions share the projections (LightGlue's bidirectional block); masked keys are padding.
            m0 = attend(qk0, qk1, v1, mask1[:, None, None, :])
            m1 = attend(qk1, qk0, v0, mask0[:, None, None, :])
            m0 = self.cross_out[i](m0.transpose(1, 2).flatten(start_dim=-2))
            m1 = self.cross_out[i](m1.transpose(1, 2).flatten(start_dim=-2))
            return x0 + self.cross_ffn[i](torch.cat([x0, m0], -1)), x1 + self.cross_ffn[i](torch.cat([x1, m1], -1))

        def forward(self, k0, k1, d0, d1, size0, size1, mask0, mask1, min_score: float):
            """Batched pairs, padded; returns (matches0 [B, N0] with -1 for none, scores0 [B, N0])."""
            x0, x1 = self.input_proj(d0), self.input_proj(d1)
            e0, e1 = self.encode(k0, size0), self.encode(k1, size1)
            km0, km1 = mask0[:, None, None, :], mask1[:, None, None, :]
            for i in range(LAYERS):
                x0 = self.self_block(i, x0, e0, km0)
                x1 = self.self_block(i, x1, e1, km1)
                x0, x1 = self.cross_block(i, x0, x1, mask0, mask1)
            md0, md1 = self.final_proj(x0), self.final_proj(x1)
            md0, md1 = md0 / DIM ** 0.25, md1 / DIM ** 0.25
            sim = torch.einsum("bmd, bnd -> bmn", md0, md1)
            valid = mask0[:, :, None] & mask1[:, None, :]
            ls2 = F.log_softmax(sim.masked_fill(~mask1[:, None, :], -math.inf), dim=2)
            ls1 = F.log_softmax(sim.masked_fill(~mask0[:, :, None], -math.inf), dim=1)
            z0 = F.logsigmoid(self.matchability(x0))
            z1 = F.logsigmoid(self.matchability(x1))
            scores = (ls2 + ls1 + z0 + z1.transpose(1, 2)).masked_fill(~valid, -math.inf)
            max0, m0 = scores.max(2)
            _, m1 = scores.max(1)
            mutual = torch.arange(m0.shape[1], device=m0.device)[None] == m1.gather(1, m0)
            score0 = torch.where(mutual & mask0, max0.exp(), torch.zeros_like(max0))
            keep = score0 > min_score
            return torch.where(keep, m0, torch.full_like(m0, -1)), score0

    return Net().to(device).eval()


# --- database ------------------------------------------------------------------------------------------------


def read_features(database: Path) -> tuple[list[int], dict, dict, dict]:
    """(image ids, keypoints xy [N, 2] float32, descriptors [N, 128] float32, image size (w, h)) from a COLMAP
    database written by its ALIKED extractor (float descriptors, ``type`` 1)."""
    con = sqlite3.connect(str(database))
    try:
        cameras = {cid: (w, h) for cid, w, h in con.execute("SELECT camera_id, width, height FROM cameras")}
        images = {iid: cameras[cid] for iid, cid in con.execute("SELECT image_id, camera_id FROM images")}
        kpts, descs = {}, {}
        for iid, rows, cols, data in con.execute("SELECT image_id, rows, cols, data FROM keypoints"):
            kpts[iid] = (np.frombuffer(data, np.float32).reshape(rows, cols)[:, :2].copy() if rows
                         else np.zeros((0, 2), np.float32))
        for iid, kind, rows, cols, data in con.execute("SELECT image_id, type, rows, cols, data FROM descriptors"):
            # COLMAP 4 stores every descriptor as bytes; ALIKED's (type 1) are 128 float32 = 512 bytes a row.
            if rows and (kind != 1 or cols != 512 or len(data) != rows * cols):
                raise ValueError(f"image {iid}: descriptors are not ALIKED's 128 float32 (type {kind}, {cols} cols)")
            descs[iid] = (np.frombuffer(data, "<f4").reshape(rows, 128).copy() if rows
                          else np.zeros((0, 128), np.float32))
    finally:
        con.close()
    ids = sorted(images)
    for iid in ids:                                      # an image without feature rows has no features
        kpts.setdefault(iid, np.zeros((0, 2), np.float32))
        descs.setdefault(iid, np.zeros((0, 128), np.float32))
    return ids, kpts, descs, images


def matched_pairs(database: Path) -> set[tuple[int, int]]:
    """The pairs that already have a matches row."""
    con = sqlite3.connect(str(database))
    try:
        return {divmod(int(pid), PAIR_BASE) for (pid,) in con.execute("SELECT pair_id FROM matches")}
    finally:
        con.close()


def write_matches(database: Path, matches: dict[tuple[int, int], np.ndarray]) -> None:
    """Raw matches [M, 2] (uint32 feature indices) per pair id1 < id2. A pair without matches also gets COLMAP's
    empty two-view geometry (no inliers, configuration 1 "undefined"), as COLMAP's matcher writes it, so that the
    verification skips it and the database looks the same as after COLMAP's own matching."""
    con = sqlite3.connect(str(database))
    try:
        con.executemany("INSERT OR REPLACE INTO matches (pair_id, rows, cols, data) VALUES (?, ?, 2, ?)",
                        [(a * PAIR_BASE + b, len(m), m.astype(np.uint32).tobytes() if len(m) else None)
                         for (a, b), m in matches.items()])
        con.executemany("INSERT OR REPLACE INTO two_view_geometries (pair_id, rows, cols, data, config) "
                        "VALUES (?, 0, 2, NULL, 1)",
                        [(a * PAIR_BASE + b,) for (a, b), m in matches.items() if not len(m)])
        con.commit()
    finally:
        con.close()


def match_pairs(ids, kpts, descs, sizes, pairs, *, model_path: Path | None = None, weights: dict | None = None,
                min_score: float = 0.1, min_matches: int = 15, device=None, budget: int = 48_000_000,
                half: bool = False, progress=None) -> dict[tuple[int, int], np.ndarray]:
    """LightGlue matches of the given pairs (id1, id2), image id1 as the first image. A pair with fewer than
    ``min_matches`` matches keeps none, as COLMAP's matcher does (it clears sets smaller than
    ``TwoViewGeometry.min_num_inliers``, 15; measured on its database). ``budget`` bounds
    batch * heads * n0 * n1 (the attention matrix) per batch."""
    import torch

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net = _build(weights if weights is not None else read_onnx_weights(model_path), device)
    if half:
        net = net.half()
    dtype = torch.float16 if half else torch.float32
    count = {i: len(kpts[i]) for i in ids}
    out: dict[tuple[int, int], np.ndarray] = {}
    todo = []
    for a, b in pairs:
        if count[a] == 0 or count[b] == 0:
            out[(a, b)] = np.zeros((0, 2), np.uint32)
        else:
            todo.append((a, b))
    # Pairs of similar sizes share a batch: 93 % of the padded attention is real work instead of 82 % (300 views).
    todo.sort(key=lambda p: (count[p[0]] // 32, count[p[1]] // 32, count[p[0]], count[p[1]]))
    K = {i: torch.from_numpy(kpts[i]).to(device, dtype) for i in ids if count[i]}
    D = {i: torch.from_numpy(descs[i]).to(device, dtype) for i in ids if count[i]}
    S = {i: torch.tensor(sizes[i], device=device, dtype=torch.float32) for i in ids}
    start, done = 0, 0
    with torch.inference_mode():
        while start < len(todo):
            n0 = n1 = 0
            end = start
            while end < len(todo):
                a, b = todo[end]
                m0, m1 = max(n0, count[a]), max(n1, count[b])
                if end > start and (end - start + 1) * HEADS * max(m0 * m1, m0 * m0, m1 * m1) > budget:
                    break
                n0, n1, end = m0, m1, end + 1
            batch = todo[start:end]
            B = len(batch)
            try:                                         # padding a batch can run out of memory as well as running it
                k0 = torch.zeros(B, n0, 2, device=device, dtype=dtype)
                k1 = torch.zeros(B, n1, 2, device=device, dtype=dtype)
                d0 = torch.zeros(B, n0, 128, device=device, dtype=dtype)
                d1 = torch.zeros(B, n1, 128, device=device, dtype=dtype)
                mask0 = torch.zeros(B, n0, dtype=torch.bool, device=device)
                mask1 = torch.zeros(B, n1, dtype=torch.bool, device=device)
                for j, (a, b) in enumerate(batch):
                    k0[j, :count[a]], d0[j, :count[a]], mask0[j, :count[a]] = K[a], D[a], True
                    k1[j, :count[b]], d1[j, :count[b]], mask1[j, :count[b]] = K[b], D[b], True
                size0 = torch.stack([S[a] for a, _ in batch])
                size1 = torch.stack([S[b] for _, b in batch])
                m, _ = net(k0, k1, d0, d1, size0, size1, mask0, mask1, min_score)
            except torch.OutOfMemoryError:
                if B == 1:
                    raise
                k0 = k1 = d0 = d1 = mask0 = mask1 = size0 = size1 = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                # GPU shared with something else, or very large pairs: the next batch is at most half this one.
                budget = max(1, min(budget, B * HEADS * max(n0 * n1, n0 * n0, n1 * n1)) // 2)
                continue
            m = m.cpu().numpy()
            for j, (a, b) in enumerate(batch):
                row = m[j, :count[a]]
                i0 = np.nonzero(row >= 0)[0]
                out[(a, b)] = (np.stack([i0, row[i0]], 1).astype(np.uint32) if len(i0) >= max(1, min_matches)
                               else np.zeros((0, 2), np.uint32))
            done += B
            start = end
            if progress:
                progress(done / max(1, len(todo)))
    del net, K, D, S
    if device.type == "cuda":
        torch.cuda.empty_cache()                         # the rest of the stage (COLMAP, the prior) needs the memory
    return out


def exhaustive_pairs(ids) -> list[tuple[int, int]]:
    ids = sorted(ids)
    return [(a, b) for n, a in enumerate(ids) for b in ids[n + 1:]]


def match_database(database: Path, *, model_path: Path, pairs=None, min_score: float = 0.1, min_matches: int = 15,
                   device=None, half: bool = False, progress=None) -> dict:
    """Match ``pairs`` (default: all) of a COLMAP database and store the raw matches. Pairs that already have
    matches keep them, as with COLMAP's matcher (all pairs after a sequential pass). Returns a record."""
    started = time.time()
    ids, kpts, descs, sizes = read_features(database)
    pairs = exhaustive_pairs(ids) if pairs is None else sorted({tuple(sorted(p)) for p in pairs if p[0] != p[1]})
    present = matched_pairs(database)
    pairs = [p for p in pairs if p not in present]
    if not pairs:
        return {"pairs": 0, "matched_pairs": 0, "matches": 0, "seconds": round(time.time() - started, 1)}
    found = match_pairs(ids, kpts, descs, sizes, pairs, model_path=model_path, min_score=min_score,
                        min_matches=min_matches, device=device, half=half, progress=progress)
    write_matches(database, found)
    return {"pairs": len(pairs), "matched_pairs": int(sum(1 for m in found.values() if len(m))),
            "matches": int(sum(len(m) for m in found.values())), "seconds": round(time.time() - started, 1)}
