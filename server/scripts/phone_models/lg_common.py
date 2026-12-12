"""Shared pieces of the phone-model scripts: the repo's LightGlue module, a batched reference matcher that also
returns scores, and the test-set file format (README.md, "Test-set layout").

Runs with numpy alone for reading and writing test sets; torch is imported only where the network runs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
LIGHTGLUE_PY = REPO / "server" / "scanforge_server" / "handheld" / "recon" / "lightglue.py"
FORMAT = "scanforge-lightglue-testset/1"
ALIGN = 16


def lightglue_module():
    """``server/.../recon/lightglue.py`` loaded by path: it needs only numpy (torch inside its functions), while
    importing it as a package member would pull in the server's settings and tools."""
    name = "scanforge_lightglue"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, LIGHTGLUE_PY)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --- reference matcher ---------------------------------------------------------------------------------------


def match_with_scores(net, kpts, descs, sizes, pairs, *, half=False, min_score=0.1, budget=48_000_000, device=None):
    """The same batching, padding and network as ``lightglue.match_pairs`` (copied loop), but returns per pair the
    raw mutual matches above ``min_score`` with their scores, before COLMAP's 15-match rule:
    {(a, b): (matches [M, 2] int32, scores [M] float32)}. ``net`` is ``lightglue._build(...)`` (``.half()`` for
    half precision)."""
    import torch

    device = device or next(net.parameters()).device
    dtype = torch.float16 if half else torch.float32
    count = {i: len(kpts[i]) for p in pairs for i in p}
    out, todo = {}, []
    for a, b in pairs:
        if count[a] == 0 or count[b] == 0:
            out[(a, b)] = (np.zeros((0, 2), np.int32), np.zeros(0, np.float32))
        else:
            todo.append((a, b))
    todo.sort(key=lambda p: (count[p[0]] // 32, count[p[1]] // 32, count[p[0]], count[p[1]]))
    K = {i: torch.from_numpy(kpts[i]).to(device, dtype) for i in count if count[i]}
    D = {i: torch.from_numpy(descs[i]).to(device, dtype) for i in count if count[i]}
    S = {i: torch.tensor(sizes[i], device=device, dtype=torch.float32) for i in count}
    heads = 4
    start = 0
    with torch.inference_mode():
        while start < len(todo):
            n0 = n1 = 0
            end = start
            while end < len(todo):
                a, b = todo[end]
                m0, m1 = max(n0, count[a]), max(n1, count[b])
                if end > start and (end - start + 1) * heads * max(m0 * m1, m0 * m0, m1 * m1) > budget:
                    break
                n0, n1, end = m0, m1, end + 1
            batch = todo[start:end]
            B = len(batch)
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
            m, s = net(k0, k1, d0, d1, size0, size1, mask0, mask1, min_score)
            m, s = m.cpu().numpy(), s.float().cpu().numpy()
            for j, (a, b) in enumerate(batch):
                row = m[j, :count[a]]
                i0 = np.nonzero(row >= 0)[0]
                out[(a, b)] = (np.stack([i0, row[i0]], 1).astype(np.int32), s[j, i0].astype(np.float32))
            start = end
    return out


def keep_rule(matches: np.ndarray, min_matches: int = 15) -> np.ndarray:
    """COLMAP's matcher clears a pair with fewer than ``min_matches`` matches (``lightglue.match_pairs``)."""
    return matches if len(matches) >= max(1, min_matches) else matches[:0]


# --- test-set file ---------------------------------------------------------------------------------------------


class Writer:
    """Little-endian raw arrays, each at a 16-byte aligned offset of one ``.bin`` file, described by a JSON manifest."""

    def __init__(self, path: Path):
        self.path, self.arrays, self.f = Path(path), {}, open(path, "wb")

    def add(self, name: str, array: np.ndarray):
        array = np.ascontiguousarray(array)
        if array.dtype.kind == "f":
            array = array.astype("<f4")
        elif array.dtype.kind in "iu":
            array = array.astype("<i4")
        pad = (-self.f.tell()) % ALIGN
        self.f.write(b"\0" * pad)
        offset = self.f.tell()
        self.f.write(array.tobytes())
        self.arrays[name] = {"dtype": {"f": "float32", "i": "int32"}[array.dtype.kind], "shape": list(array.shape),
                             "offset": offset, "nbytes": array.nbytes}

    def close(self):
        self.f.close()
        return self.arrays


def read_testset(directory: Path) -> tuple[dict, dict[str, np.ndarray]]:
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(f"{directory}: not a {FORMAT} test set")
    blob = (directory / manifest["file"]).read_bytes()
    arrays = {}
    for name, a in manifest["arrays"].items():
        dtype = {"float32": "<f4", "int32": "<i4"}[a["dtype"]]
        arrays[name] = np.frombuffer(blob, dtype, count=int(np.prod(a["shape"])) if a["shape"] else 1,
                                     offset=a["offset"]).reshape(a["shape"])
    return manifest, arrays


def ragged(offsets: np.ndarray, values: np.ndarray, i: int) -> np.ndarray:
    return values[offsets[i]:offsets[i + 1]]
