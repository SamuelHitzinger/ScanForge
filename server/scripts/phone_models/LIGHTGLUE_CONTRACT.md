# LightGlue on Core ML: the interface (contract version 1, 2026-12-12)

Everything the phone needs to run LightGlue from the converted packages and get the matches the PC gets. The
reference implementation of every step below is `lightglue_export.py` (`prepare`, `rotary`, `postprocess`) in this
folder; where this text and that code disagree, the code is right and this file is a bug.

The network is COLMAP 4.2.1's ALIKED LightGlue (`aliked-lightglue.onnx`, SHA-256
`b9a5de7204648b18a8cf5dcac819f9d30de1a5961ef03756803c8b86c2dceb8d`; 9 layers, 256 dims, 4 heads, no early stop, no
pruning), the same weights the PC reads in `server/scanforge_server/handheld/recon/lightglue.py`. The packages
contain the network up to, not including, the final assignment. The assignment (similarity, double log-softmax,
mutual nearest neighbour, score threshold) runs on the host in single precision (section 5).

## 1. Packages

ML Program packages, minimum deployment target iOS 18, built by `convert_lightglue.py` (coremltools 9.0, torch
2.7.0, in WSL Ubuntu) and archived by `package_models.py`. They are on the PC in
`%USERPROFILE%\ScanForgeServer\data\experiments\iphone-phase0-20261211\networks\coreml\packages\`: each
`<name>.mlpackage` folder, a single-file `<name>.mlpackage.zip` next to it (ZIP_STORED, the folder as top-level
entry, no data descriptors, no Zip64) and `MANIFEST.json` (name, precision, batch, shapes, input and output names,
bytes, SHA-256 of each zip). **Checked with coremltools on a Mac M2 (CHECK-RESULTS.md, fixed-size B1 packages, 900 real pairs): float32 on CPU reproduces 99.99 to 100 % of the PyTorch float32 matches, float16 on GPU 99.06 to 99.32 %, float16 on the Mac's Neural Engine only 97.5 to 98.5 % (below the line; the phone's Neural Engine is unchecked).**
A CI workflow that converts and checks them on macOS (artifact `lightglue-coreml`) is planned, not written.

| Package | Precision | Batch B | Keypoint shapes (N0, N1) |
|---|---|---:|---|
| `LightGlueF32_B1.mlpackage` | float32 program | 1 | every pair of buckets: 7 x 7 = 49 shapes |
| `LightGlueF32_B4.mlpackage` | float32 | 4 | every pair of buckets: 49 shapes |
| `LightGlueF32_B16.mlpackage` | float32 | 16 | N0, N1 <= 1024: 5 x 5 = 25 shapes |
| `LightGlueF16_B1.mlpackage`, `_B4`, `_B16` | float16 program | as above | as above |
| `LightGlueF32_B1N256`, `_B1N512`, `_B1N1024` `.mlpackage` | float32 | 1 | fixed (N, N): controls for what flexibility costs |
| `LightGlueF16_B1N256`, `_B1N512`, `_B1N1024` `.mlpackage` | float16 | 1 | fixed (N, N) |

Sizes: float32 packages 50.4 MB, float16 25.3 MB (weights dominate; the shapes add a few kB). Operations: 1,418
(float32) and 1,442 (float16: 12 casts and 12 constants more) in every package; all 36 attentions (9 layers x 2 self + 2 cross) are the
fused iOS 18 `scaled_dot_product_attention` op, none was expanded. A model fed zeros of its declared (default)
shape is a valid timing input (default shape of the enumerated packages: (B, 512, 512)); real inputs are needed for
correctness only.

Buckets: **256, 384, 512, 768, 1024, 1536, 2048**. N0 and N1 are chosen independently (asymmetric shapes are
enumerated). Batch sizes are separate packages (an enumerated batch dimension made the converter add shape
arithmetic in front of every attention). The bound is B * max(N0, N1)^2 <= 16 * 1024^2.

Precision and compute units: a float32 program never runs on the Neural Engine (Apple: float32-typed models bar the
Neural Engine); use `.cpuOnly` or `.cpuAndGPU`. A float16 program may run on any unit. Inputs and outputs of **all**
packages are float32 multi-arrays; the float16 packages cast inside.

## 2. Inputs

All inputs are `MLMultiArray` of `Float32`, C-contiguous (row-major), shapes exactly one of the package's
enumerated shapes, all inputs of one call taken from the **same** (B, N0, N1).

| Name | Shape | Content |
|---|---|---|
| `desc0` | [B, N0, 128] | image 0 descriptors |
| `desc1` | [B, N1, 128] | image 1 descriptors |
| `cos0` | [B, N0, 64] | rotary cos of image 0 keypoints |
| `sin0` | [B, N0, 64] | rotary sin of image 0 keypoints |
| `cos1` | [B, N1, 64] | rotary cos of image 1 keypoints |
| `sin1` | [B, N1, 64] | rotary sin of image 1 keypoints |
| `mask0` | [B, N0] | additive mask of image 0: `0.0` real keypoint, `-30000.0` padding |
| `mask1` | [B, N1] | additive mask of image 1 |

Per batch item b with n0 real keypoints in image 0 and n1 in image 1 (n0 <= N0, n1 <= N1):

- **Rows 0 .. n-1 are the real keypoints, in the image's feature order** (the row index is the keypoint index that
  the matches refer to). Rows n .. N-1 are padding.
- **Descriptors**: ALIKED-N16ROT descriptors exactly as the extractor produced them (on the PC: COLMAP's database,
  128 float32 per keypoint, unchanged). Padding rows: **zeros** (what `prepare` writes). The mask is a finite
  penalty of -30000 on the attention logits, not a removal: padded descriptors with large values can outweigh it,
  and values beyond the half-precision range become infinite inside a float16 package (seen in PyTorch with padded
  descriptors of 100000: real rows changed, float16 outputs not finite). Padded rows with values of the size of
  real descriptors were tested and changed nothing (section 6).
- **Masks**: exactly `0.0` for rows < n, exactly `-30000.0` for rows >= n. No other values (not minus infinity:
  it gives NaN in half precision).
- **Rotary cos/sin**, computed on the host in float32 (or double, then rounded to float):
  1. `(x, y)` = the keypoint position as stored by COLMAP (pixels, as in the database's `keypoints` table, columns
     0 and 1; do not add or subtract 0.5). `(w, h)` = that image's camera width and height in pixels.
  2. Normalise: `u = (x - w/2) / (max(w, h)/2)`, `v = (y - h/2) / (max(w, h)/2)`.
  3. For j = 0 .. 31: `a_j = Wr[j][0] * u + Wr[j][1] * v` (table below).
  4. `cos[n][2j] = cos[n][2j+1] = cos(a_j)`, `sin[n][2j] = sin[n][2j+1] = sin(a_j)` (each value twice, interleaved).
  Padding rows: zeros (any value in [-1, 1] is harmless).
- **Unused batch items** (a batch with fewer than B pairs): zeros with both masks all `-30000.0`, or a copy of a
  real item; ignore their outputs.

`Wr` [32, 2] (float32, row-major; also written as `rotary_wr.json` next to the packages by `convert_lightglue.py`;
`posenc.Wr.weight` of the ONNX file):

| j | Wr[j][0] | Wr[j][1] |
|---:|---:|---:|
| 0 | -0.32847467064857483 | -0.5282295942306519 |
| 1 | -0.06410510838031769 | -0.10779304802417755 |
| 2 | 0.1820475161075592 | -0.8325843214988708 |
| 3 | -0.07791043072938919 | 0.07955481857061386 |
| 4 | 1.0081008672714233 | 1.1342767477035522 |
| 5 | -0.07487935572862625 | 0.1500229388475418 |
| 6 | -1.0085090398788452 | 0.9654143452644348 |
| 7 | -1.998714566230774 | 1.404664397239685 |
| 8 | -0.1660669445991516 | 0.24930168688297272 |
| 9 | 1.1658817529678345 | 0.8954464793205261 |
| 10 | 1.1320574283599854 | -0.12430474162101746 |
| 11 | 0.26563161611557007 | -0.23923297226428986 |
| 12 | 1.7650951147079468 | -0.09943495690822601 |
| 13 | -1.832439661026001 | -0.8233215808868408 |
| 14 | 3.0532379150390625 | 2.3914225101470947 |
| 15 | 1.5237740278244019 | 0.06835322082042694 |
| 16 | -0.5322550535202026 | -0.2722557783126831 |
| 17 | -1.545682430267334 | 1.3653807640075684 |
| 18 | -3.255223274230957 | 0.4575885832309723 |
| 19 | 1.6605513095855713 | -0.37748298048973083 |
| 20 | -0.39280006289482117 | 0.07318827509880066 |
| 21 | -1.3846435546875 | 3.8845632076263428 |
| 22 | 0.21677075326442719 | 1.3941338062286377 |
| 23 | 0.41463127732276917 | -0.5619586110115051 |
| 24 | 0.01757282391190529 | 0.278095543384552 |
| 25 | 0.3280697762966156 | -1.6097601652145386 |
| 26 | 0.13439874351024628 | 2.191577672958374 |
| 27 | 1.273335337638855 | 0.6784275770187378 |
| 28 | -0.6841570734977722 | 0.47736164927482605 |
| 29 | -0.8018239140510559 | 1.1600300073623657 |
| 30 | -0.9483504295349121 | -0.31166526675224304 |
| 31 | 0.22662968933582306 | 1.5304337739944458 |

Why cos/sin are inputs: the angles reach about 5 radians; computed in a float16 graph they carry about 5 times the
rounding of fed values. Measured in PyTorch half precision on 51 duck pairs: 99.27 % of the float32 matches
reproduced with fed cos/sin, 98.83 % with angles in the graph.

## 3. Outputs

| Name | Shape | Content |
|---|---|---|
| `mdesc0` | [B, N0, 256] float32 | projected descriptors of image 0, already divided by 256^0.25 = 4 |
| `mdesc1` | [B, N1, 256] float32 | projected descriptors of image 1, same |
| `logit0` | [B, N0] float32 | matchability logit of image 0 (before log-sigmoid) |
| `logit1` | [B, N1] float32 | matchability logit of image 1 |

Rows >= n of each item are finite but meaningless: use rows 0 .. n0-1 and 0 .. n1-1 only. Core ML may return
outputs with padded strides; read them through the array's `strides`, not by assuming contiguity.

## 4. When not to call the model

- n0 = 0 or n1 = 0: the pair has no matches; do not call the model (an all-padding side makes the cross attention
  meaningless).
- n > 2048: not covered by the packages. The PC's in-hand frames have at most 877 (test sets); standing frames up
  to about 2,300. Cap the keypoints (keep the highest-scoring 2048) or add a larger bucket; say which in the log.

## 5. Post-processing (host, float32), per batch item

Inputs: `md0` = mdesc0[b, 0..n0-1, :] (n0 x 256), `md1` = mdesc1[b, 0..n1-1, :], `z0` = logit0[b, 0..n0-1],
`z1` = logit1[b, 0..n1-1], `min_score = 0.1`.

```
S[i][j]   = dot(md0[i], md1[j])                               # n0 x n1, float32 (e.g. vDSP / BLAS sgemm)
row[i][j] = S[i][j] - logsumexp_j'(S[i][j'])                  # log-softmax over j for each i
col[i][j] = S[i][j] - logsumexp_i'(S[i'][j])                  # log-softmax over i for each j
P[i][j]   = row[i][j] + col[i][j] + logsigmoid(z0[i]) + logsigmoid(z1[j])
            logsigmoid(z) = -log(1 + exp(-z)), computed stably: z < 0 ? z - log1p(exp(z)) : -log1p(exp(-z))
            logsumexp(x)  = m + log(sum(exp(x - m))), m = max(x)
m0[i] = argmax_j P[i][j]   (first index on ties)
m1[j] = argmax_i P[i][j]   (first index on ties)
for i in 0 .. n0-1:
    if m1[m0[i]] == i and exp(P[i][m0[i]]) > min_score:      # mutual, and strictly above 0.1
        match (i, m0[i]) with score exp(P[i][m0[i]])
```

The matches come out in ascending i. Then COLMAP's matcher rule: **a pair with fewer than 15 matches keeps none**
(`min_num_inliers` 15; `lightglue.match_pairs` does the same). Matches are (index in image 0, index in image 1)
with image 0 the first image of the pair; on the PC a pair is ordered (image_id1, image_id2) with
image_id1 < image_id2, image 0 = image_id1.

## 6. Choosing shapes

For a pair: N0 = the smallest bucket >= n0, N1 = the smallest bucket >= n1 (independently). Group pairs with the
same (N0, N1) and run them through the B=16 package (if N0, N1 <= 1024), else B=4, with B=1 for the rest or for
latency. Known defect of the selectable-count packages (review, 2026-12-13): `convert_lightglue.py` gives every input the
full list of (B, N0, N1) combinations, so each input carries 49 (or 25) enumerated shapes of which only 7 (or 5) are
distinct. On the phone these packages took 16 to 35 s to load under the `all` setting and never went to the Neural
Engine. They are not used by the current design; fix the conversion before relying on them.
**On the iPhone 16 Pro Max batching did not pay** (2026-12-13: 4 pairs cost 6.9 times one pair and 16 pairs
23.5 times on the GPU), and only the fixed-size packages went to the Neural Engine; there, use one pair per call in
a fixed-size package (plan section 7.3). Padding to a larger size was checked in Core ML on one pair
(`CHECK-RESULTS.md`). Padding tested in PyTorch on CUDA (51 duck pairs): random instead of zero padded rows
gave the same match counts and the same overlap with the reference in float32 and float16; padding to a larger N
left float32 unchanged and changed 1 of 3,170 float16 matches (float noise of a longer reduction).

Bucket counts of the saved scans (larger endpoint of a pair, from the test sets): duck CX 256: 71, 384: 966,
512: 847, 768: 141; fixture_b CX 256: 8, 384: 60, 512: 213, 768: 1611, 1024: 206; turn_a CX 256: 949, 384: 253.

## 7. Test data

- A small real fixture in the repo for CI is planned, not made yet.
- Full test sets of the three saved scans (duck 2,025 pairs, fixture_b 2,098, turn_a 1,202; same format):
  `%USERPROFILE%\ScanForgeServer\data\experiments\iphone-phase0-20261211\networks\data\<case>\` on the PC.
  `ref_fp32_*` are the PyTorch single-precision matches (before the 15-match rule) and `colmap_*` COLMAP's own stored
  raw matches (after it).

## 8. Agreement to expect

Measured for the fixed-size packages on a Mac on 300 pairs per case (`CHECK-RESULTS.md`, 2026-12-13): float32 on
the CPU 99.99 to 100 % of the reference matches; float16 on the GPU 99.06 to 99.32 %; float16 on that Mac's Neural
Engine 97.50 to 98.53 %, with a compile error logged at load, so what ran there is unsettled. Not measured on the
phone. What the PyTorch versions of the same graph reach against the PyTorch float32 reference on the full test
sets (REPORT.md of the experiment): float32 export network 99.9 % of the
matches identical (51 duck pairs); float16 network with this float32 post-processing (CUDA) 99.23 % (duck),
99.40 % (fixture_b), 99.44 % (turn_a) of the reference matches, 99.95 % of pairs agreeing on matched or not. For
scale: the PC's own float32 batched matcher reproduces 99.1 to 99.6 % of COLMAP's ONNX matches. A phone result far
below these is a bug, not precision.
