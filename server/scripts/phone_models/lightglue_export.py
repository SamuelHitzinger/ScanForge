"""LightGlue (COLMAP's ALIKED export) as a Core ML-friendly PyTorch module, its input preparation and its
post-processing. The interface is LIGHTGLUE_CONTRACT.md; this file is the reference for it.

Same network and weights as ``server/.../recon/lightglue.py`` (``_build``), rearranged for conversion, not changed:
- the graph ends before the final assignment: it returns the projected descriptors of both images (already divided
  by 256 ** 0.25) and the two matchability logits; similarity, double log-softmax, mutual nearest neighbour and the
  score threshold are ``postprocess`` below, in single precision, outside the model;
- padding is masked with additive masks fed as inputs (0 for a real keypoint, ``MASK_PAD`` for padding): no boolean
  masks, no minus infinity in the graph;
- rotary encoding: cos and sin of the keypoint angles are inputs computed in single precision (``rotary="input"``),
  or the graph computes them from normalised keypoints (``rotary="graph"``);
- the self-attention projection Wqkv is split into q, k, v and two extra row blocks that give rotate_half(q) and
  rotate_half(k) directly (rows permuted and negated: exact), so the graph needs no rank-5 rearrangement;
- the division of the final projection by 256 ** 0.25 = 4 is folded into its weights (exact, a power of two).

numpy for ``prepare``/``postprocess``; torch only for the module."""

from __future__ import annotations

import numpy as np

DIM, HEADS, LAYERS, HEAD_DIM = 256, 4, 9, 64
MASK_PAD = -30000.0                 # additive mask for padding: finite and safe in half precision (max 65504)


# --- host side (Swift ports these) ----------------------------------------------------------------------------


def normalise(kpts: np.ndarray, size) -> np.ndarray:
    """Keypoints in pixels (as stored by COLMAP) -> LightGlue's normalised coordinates, float32:
    (xy - (w, h) / 2) / (max(w, h) / 2)."""
    w, h = float(size[0]), float(size[1])
    shift = np.array([w / 2, h / 2], np.float32)
    scale = np.float32(max(w, h) / 2)
    return ((kpts.astype(np.float32) - shift) / scale).astype(np.float32)


def rotary(kpts_norm: np.ndarray, wr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """cos and sin [N, 64] of the angles wr @ p, each angle repeated twice (interleaved: 0,0,1,1,...)."""
    angles = kpts_norm.astype(np.float32) @ wr.astype(np.float32).T          # [N, 32]
    return (np.repeat(np.cos(angles), 2, axis=-1).astype(np.float32),
            np.repeat(np.sin(angles), 2, axis=-1).astype(np.float32))


def prepare(kpts0, kpts1, desc0, desc1, size0, size1, n0_pad: int, n1_pad: int, wr: np.ndarray,
            rotary_mode: str = "input", pad_desc: str = "zeros", rng=None) -> dict[str, np.ndarray]:
    """One pair as the model's inputs with batch 1 (stack several along axis 0 for a batch). Padded rows: zeros
    (``pad_desc="random"`` fills padded descriptors and keypoints with noise, for the padding test)."""
    n0, n1 = len(kpts0), len(kpts1)
    if n0 > n0_pad or n1 > n1_pad:
        raise ValueError("more keypoints than the padded size")
    out = {}
    for s, k, d, size, npad in (("0", kpts0, desc0, size0, n0_pad), ("1", kpts1, desc1, size1, n1_pad)):
        n = len(k)
        kn = np.zeros((npad, 2), np.float32)
        dd = np.zeros((npad, 128), np.float32)
        if pad_desc == "random":
            rng = rng or np.random.default_rng(0)
            kn[n:] = rng.uniform(-1, 1, (npad - n, 2))
            dd[n:] = rng.normal(0, 1, (npad - n, 128))
        kn[:n] = normalise(k, size)
        dd[:n] = d
        mask = np.full(npad, MASK_PAD, np.float32)
        mask[:n] = 0
        out[f"desc{s}"] = dd[None]
        out[f"mask{s}"] = mask[None]
        if rotary_mode == "input":
            c, si = rotary(kn, wr)
            out[f"cos{s}"], out[f"sin{s}"] = c[None], si[None]
        else:
            out[f"kpts{s}"] = kn[None]
    return out


def _log_softmax(x: np.ndarray, axis: int) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=axis, keepdims=True))


def _log_sigmoid(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -x)


def postprocess(mdesc0: np.ndarray, mdesc1: np.ndarray, logit0: np.ndarray, logit1: np.ndarray, n0: int, n1: int,
                min_score: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """LightGlue's final assignment for one pair, float32, on the real rows only: mdesc [N, 256], logit [N] as the
    model returns them (padded rows are ignored). Returns (matches [M, 2] int32 as (i0, i1), scores [M] float32):
    mutual nearest neighbours whose exp(score) > min_score. COLMAP's 15-match rule is applied after this."""
    if n0 == 0 or n1 == 0:
        return np.zeros((0, 2), np.int32), np.zeros(0, np.float32)
    md0 = mdesc0[:n0].astype(np.float32)
    md1 = mdesc1[:n1].astype(np.float32)
    sim = md0 @ md1.T                                                         # [n0, n1]
    scores = (_log_softmax(sim, 1) + _log_softmax(sim, 0)
              + _log_sigmoid(logit0[:n0].astype(np.float32))[:, None]
              + _log_sigmoid(logit1[:n1].astype(np.float32))[None, :])
    m0 = scores.argmax(1)                                                     # first index on ties, as torch
    m1 = scores.argmax(0)
    max0 = scores[np.arange(n0), m0]
    mutual = m1[m0] == np.arange(n0)
    score0 = np.where(mutual, np.exp(max0), 0.0).astype(np.float32)
    keep = score0 > min_score
    i0 = np.nonzero(keep)[0]
    return np.stack([i0, m0[i0]], 1).astype(np.int32), score0[i0]


# --- the module -----------------------------------------------------------------------------------------------


def split_weights(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """COLMAP's LightGlue weights (``lightglue.read_onnx_weights``) rearranged for ``ExportNet``."""
    w = {k: v.astype(np.float32) for k, v in weights.items()}
    out = {"input_proj.weight": w["input_proj.weight"], "input_proj.bias": w["input_proj.bias"],
           "wr": w["posenc.Wr.weight"]}
    rows = lambda t: np.array([h * 3 * HEAD_DIM + d * 3 + t for h in range(HEADS) for d in range(HEAD_DIM)])
    # rotate_half on each head's 64 channels: new[2j] = -x[2j+1], new[2j+1] = x[2j]
    src = np.array([r + 1 if r % 2 == 0 else r - 1 for r in range(DIM)])
    sign = np.array([-1.0 if r % 2 == 0 else 1.0 for r in range(DIM)], np.float32)
    for i in range(LAYERS):
        t = f"transformers.{i}"
        W, b = w[f"{t}.self_attn.Wqkv.weight"], w[f"{t}.self_attn.Wqkv.bias"]
        Wq, Wk, Wv = (W[rows(j)] for j in range(3))
        bq, bk, bv = (b[rows(j)] for j in range(3))
        out[f"{i}.self_qkv.weight"] = np.concatenate([Wq, Wk, Wv, Wq[src] * sign[:, None], Wk[src] * sign[:, None]])
        out[f"{i}.self_qkv.bias"] = np.concatenate([bq, bk, bv, bq[src] * sign, bk[src] * sign])
        for name, key in (("self_out", "self_attn.out_proj"), ("cross_qk", "cross_attn.to_qk"),
                          ("cross_v", "cross_attn.to_v"), ("cross_out", "cross_attn.to_out")):
            out[f"{i}.{name}.weight"], out[f"{i}.{name}.bias"] = w[f"{t}.{key}.weight"], w[f"{t}.{key}.bias"]
        for block, key in (("self_ffn", "self_attn"), ("cross_ffn", "cross_attn")):
            for j in ("0", "1", "3"):
                out[f"{i}.{block}.{j}.weight"] = w[f"{t}.{key}.ffn.{j}.weight"]
                out[f"{i}.{block}.{j}.bias"] = w[f"{t}.{key}.ffn.{j}.bias"]
    last = f"log_assignment.{LAYERS - 1}"
    out["final_proj.weight"] = w[f"{last}.final_proj.weight"] / 4.0           # / 256 ** 0.25, exact
    out["final_proj.bias"] = w[f"{last}.final_proj.bias"] / 4.0
    out["matchability.weight"] = w[f"{last}.matchability.weight"]
    out["matchability.bias"] = w[f"{last}.matchability.bias"]
    return out


def build(weights: dict[str, np.ndarray], rotary_mode: str = "input", layout: str = "reshape"):
    """ExportNet with COLMAP's weights (raw ``read_onnx_weights`` dict), eval mode, float32. ``layout``: how heads
    are split and merged, "reshape" (reshape + transpose, 1,418 operations converted) or "split" (split/stack and
    slice/concat, 2,192); same values. Both convert without shape arithmetic as long as the batch size is fixed in
    the package (convert_lightglue.py); with an enumerated batch size the converter adds shape and tile operations
    in front of every attention, because each input carries its own symbolic batch dimension."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    sw = split_weights(weights)

    def linear(name):
        W = sw[f"{name}.weight"]
        layer = nn.Linear(W.shape[1], W.shape[0])
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(W))
            layer.bias.copy_(torch.from_numpy(sw[f"{name}.bias"]))
        return layer

    def ffn(name):
        norm = nn.LayerNorm(2 * DIM)
        with torch.no_grad():
            norm.weight.copy_(torch.from_numpy(sw[f"{name}.1.weight"]))
            norm.bias.copy_(torch.from_numpy(sw[f"{name}.1.bias"]))
        return nn.Sequential(linear(f"{name}.0"), norm, nn.GELU(), linear(f"{name}.3"))

    class ExportNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_proj = linear("input_proj")
            self.self_qkv = nn.ModuleList(linear(f"{i}.self_qkv") for i in range(LAYERS))
            self.self_out = nn.ModuleList(linear(f"{i}.self_out") for i in range(LAYERS))
            self.self_ffn = nn.ModuleList(ffn(f"{i}.self_ffn") for i in range(LAYERS))
            self.cross_qk = nn.ModuleList(linear(f"{i}.cross_qk") for i in range(LAYERS))
            self.cross_v = nn.ModuleList(linear(f"{i}.cross_v") for i in range(LAYERS))
            self.cross_out = nn.ModuleList(linear(f"{i}.cross_out") for i in range(LAYERS))
            self.cross_ffn = nn.ModuleList(ffn(f"{i}.cross_ffn") for i in range(LAYERS))
            self.final_proj = linear("final_proj")
            self.matchability = linear("matchability")
            self.register_buffer("wr", torch.from_numpy(sw["wr"]))

        @staticmethod
        def heads(t):                                    # [B, N, 256] -> [B, 4, N, 64]
            if layout == "reshape":
                return t.unflatten(-1, (HEADS, HEAD_DIM)).transpose(1, 2)
            return torch.stack(t.split(HEAD_DIM, dim=-1), dim=1)

        @staticmethod
        def merge(t):                                    # [B, 4, N, 64] -> [B, N, 256]
            if layout == "reshape":
                return t.transpose(1, 2).flatten(start_dim=-2)
            return torch.cat([t[:, h] for h in range(HEADS)], dim=-1)

        def angles(self, kpts):                          # graph rotary: [B, N, 2] -> cos, sin [B, N, 64]
            a = torch.matmul(kpts, self.wr.t())
            c, s = torch.cos(a), torch.sin(a)
            return (torch.stack([c, c], -1).flatten(start_dim=-2), torch.stack([s, s], -1).flatten(start_dim=-2))

        def self_block(self, i, x, cos, sin, mask):
            q, k, v, qr, kr = self.self_qkv[i](x).split(DIM, dim=-1)
            q = q * cos + qr * sin
            k = k * cos + kr * sin
            context = F.scaled_dot_product_attention(self.heads(q), self.heads(k), self.heads(v), attn_mask=mask)
            message = self.self_out[i](self.merge(context))
            return x + self.self_ffn[i](torch.cat([x, message], -1))

        def cross_block(self, i, x0, x1, mask0, mask1):
            qk0, qk1 = self.heads(self.cross_qk[i](x0)), self.heads(self.cross_qk[i](x1))
            v0, v1 = self.heads(self.cross_v[i](x0)), self.heads(self.cross_v[i](x1))
            m0 = self.cross_out[i](self.merge(F.scaled_dot_product_attention(qk0, qk1, v1, attn_mask=mask1)))
            m1 = self.cross_out[i](self.merge(F.scaled_dot_product_attention(qk1, qk0, v0, attn_mask=mask0)))
            return x0 + self.cross_ffn[i](torch.cat([x0, m0], -1)), x1 + self.cross_ffn[i](torch.cat([x1, m1], -1))

        def run(self, desc0, desc1, cos0, sin0, cos1, sin1, mask0, mask1):
            cos0, sin0 = cos0.repeat(1, 1, HEADS), sin0.repeat(1, 1, HEADS)      # [B, N, 64] -> [B, N, 256]
            cos1, sin1 = cos1.repeat(1, 1, HEADS), sin1.repeat(1, 1, HEADS)
            km0, km1 = mask0[:, None, None, :], mask1[:, None, None, :]
            x0, x1 = self.input_proj(desc0), self.input_proj(desc1)
            for i in range(LAYERS):
                x0 = self.self_block(i, x0, cos0, sin0, km0)
                x1 = self.self_block(i, x1, cos1, sin1, km1)
                x0, x1 = self.cross_block(i, x0, x1, km0, km1)
            return (self.final_proj(x0), self.final_proj(x1),
                    self.matchability(x0).squeeze(-1), self.matchability(x1).squeeze(-1))

    class InputRotary(ExportNet):
        def forward(self, desc0, desc1, cos0, sin0, cos1, sin1, mask0, mask1):
            return self.run(desc0, desc1, cos0, sin0, cos1, sin1, mask0, mask1)

    class GraphRotary(ExportNet):
        def forward(self, desc0, desc1, kpts0, kpts1, mask0, mask1):
            c0, s0 = self.angles(kpts0)
            c1, s1 = self.angles(kpts1)
            return self.run(desc0, desc1, c0, s0, c1, s1, mask0, mask1)

    net = {"input": InputRotary, "graph": GraphRotary}[rotary_mode]()
    return net.eval()


INPUTS = {"input": ["desc0", "desc1", "cos0", "sin0", "cos1", "sin1", "mask0", "mask1"],
          "graph": ["desc0", "desc1", "kpts0", "kpts1", "mask0", "mask1"]}
OUTPUTS = ["mdesc0", "mdesc1", "logit0", "logit1"]
