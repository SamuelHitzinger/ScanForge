# ScanForge Handheld Scan — r1 (after research + Astra round 1)

Changes vs draft-r0: experiment-first phasing; hand exclusion as the central problem;
replaceable pose back-end (masked COLMAP, BundleSDF, depth consistency) chosen by benchmark;
one capture API (AVFoundation), sensor chosen by measurement; scale only when evidence supports
it; hand-aware dense/texture; consistency checker as the "second model"; bounded bundle size.
Licence: personal non-commercial project (user, 2026-10-28) → non-commercial research code
(BundleSDF, FoundationPose, DUSt3R/MASt3R, VGGT, Inria splatting code) is allowed.

## 1. Goal and supported envelope
Scan a rigid 5–30 cm object by turning it in your hand in front of the phone, getting a metric
(or explicitly unscaled) mesh where every region is labelled measured / unobserved / inferred.
- **Initially supported:** rigid, matte, textured, non-symmetric objects; broad diffuse light;
  phone on a stand; slow turning.
- **Detected and explained, not silently reconstructed:** low-texture / symmetric (pose not
  observable), glossy, transparent, deformable, thin. Recovery suggestions: reveal an
  asymmetric feature, return to a known view, stick removable texture/markers on, or use the
  existing static Object Capture / web flow.

## 2. Architecture
- **Phone = dependable recorder + capture-quality feedback.** Never the source of truth.
- **PC = reconstruction** with a replaceable pose back-end. All raw-as-delivered observations
  are kept so poses can be re-estimated and everything re-fused (the conversation's "keep the
  history, correct the past").
- **Frames:** object frame O (virtual static object), camera frame C, phone/world frame W
  (only for display/IMU). Per frame we estimate T_CO (object→camera). Phone motion needs no
  separate modelling; ARKit/CoreMotion poses are never used as object poses or for scale.
- **Key physical fact:** within one grip the hand moves rigidly-ish with the object, so leaked
  hand pixels are *consistent* across views and reconstruct as fake geometry (they are not
  rejected as outliers like the static background is). Hence hands are a first-class label.

## 3. Labels (everywhere, phone and PC)
`object` · `occluder` (hand/fingers, other) · `uncertain` (boundary band, mask disagreement) ·
`background`. Two derived masks per frame:
- **pose mask** = eroded `object` (conservative; drives feature extraction and pose).
- **surface mask** = `object` validated by multi-view consistency (drives dense fusion and texture).
Occluder-covered object surface = **unobserved**, never free space.

## 4. Phase 0 — de-risking experiments (no app UI work)
Goal: learn whether segmentation, pose, or scale is the blocker before building capture UX.
- **E0 sensor/API probe:** small probe build (or Record3D-style recorder if the user prefers
  buying one) that enumerates formats on the user's iPhone for `builtInLiDARDepthCamera` and
  `builtInTrueDepthCamera` via AVFoundation; records synchronized RGB-D with calibration,
  distortion LUT, depth type/accuracy, filtering off where supported, dropped-frame counts.
  Compare sensors on a flat target and two small objects at 20/30/40/50 cm and 0°/45°: bias,
  noise, invalid pixels, edge bleeding, RGB sharpness. → pick ONE default sensor for Phase 1.
- **E1 pose with perfect masks:** 3 handheld clips (textured matte box/figure, low-texture
  object, near-symmetric object), ~45 s each, phone on stand. Masks: SAM 2.1 video on PC,
  then manually corrected (review tool) → run (a) object-masked COLMAP, (b) BundleSDF
  (WSL2/Docker; RTX 5080 = Blackwell sm_120 needs CUDA ≥12.8 builds, may require patching —
  timebox 1 day), (c) MASt3R-SLAM / VGGT on masked frames as initialiser. Metrics: registered
  fraction, loop-closure drift after a full turn, reprojection, visual mesh check.
- **E2 automatic masks:** same clips with automatic object+hand masks (SAM 2.1 video with
  object prompt + "hand" prompt via Grounding DINO; optionally SAM 3 if obtainable) → how much
  pose quality drops vs E1.
- **E3 scale:** depth-vs-SfM scale on E1 clips against caliper dimensions and the known STL of
  a 3D-printed reference part.
- **Exit criteria for Phase 1:** textured object registers ≥90 % of keyframes in one
  component with drift < 1° per turn; automatic masks within 2× of corrected-mask error;
  scale error ≤1 % or a clear decision to ship "unscaled + manual scale".

## 5. Phase 1 — smallest end-to-end slice
**Phone (native app, new "Handheld" mode):**
- One sensor (from E0), one AVFoundation session: `AVCaptureDataOutputSynchronizer` (video +
  depth), locked focus/exposure/white balance after a 2 s settle, stabilisation off, CoreMotion
  attitude logged (orientation evidence only). No concurrent full-res stills in Phase 1.
- Phone on a stand. Flow: frame object → "hold upright, still" (2 s, first keyframe = up-axis
  candidate) → turn slowly one full turn + tilt → stop. 30–60 s cap. One continuous grip.
- Feedback only: recording status, object-in-frame, blur/too-fast warning (sharpness + optical
  flow magnitude; *not* "degrees turned"), too close/far from depth. No live 3D model.
- Bundle v1 (versioned): HEVC video (high bitrate, timestamps), depth as lossless-compressed
  float16 chunks (+ validity/confidence if the API provides it; none is invented), per-frame
  JSON lines (timestamp, intrinsics, calibration, lens distortion, exposure/ISO, attitude),
  `manifest.json` (sensor, formats, transforms incl. orientation/mirroring, app build).
  Budget: ~300 MB/min at LiDAR resolution before video; TrueDepth 640×480 ~1.7 GB/min raw →
  compress + upload a keyframe subset first, full data on demand; full bundle kept on phone
  until the job succeeds.
- Upload: existing chunked protocol, new `input_type = "handheld"`; job ID + file IDs persisted
  so an upload resumes after app relaunch; foreground upload required (stated in UI).

**PC pipeline `handheld` (separate routing; static-scene stages disabled):**
| Stage | What |
|---|---|
| ingest | decode bundle; keep full sequence; candidate keyframes by object-region sharpness, overlap, baseline, occlusion; bridge frames kept around fast turns |
| masks | SAM 2.1 video: object prompt (phone tap / first frame) + occluder prompt ("hand"); labels per §3; review gate with tap correction + propagation |
| poses | back-end chosen by Phase 0 (default: object-masked COLMAP on pose masks, sequential + loop-detection matching); extra frames retrieved when registration breaks; disconnected components kept, never forced |
| depth check | rectified sensor depth vs SfM geometry per keyframe → per-frame residuals; flags pose failures, mask leaks, depth bias |
| scale | interior samples only (depth-discontinuity + mask-boundary rejection), balanced per view, bootstrap over frame groups, systematic floor from E3 calibration; accept only if uncertainty < threshold, else **unscaled** + existing manual scale tool |
| orient | up from the registered upright keyframe (gravity in that camera frame → O); manual up-axis correction in viewer |
| dense | PatchMatch on images with occluder pixels blanked (object ∪ uncertain kept), fusion with surface masks; source views must have valid object pixels; geometric consistency on |
| mesh/texture | OpenMVS with occluder-blanked images; verify OpenMVS 2.4 mask support (`--mask-path` / ignore-label) else per-face visibility filter; RefineMesh off unless masks/visibility validated |
| coverage | per-vertex support (views, angle, residual) → measured / weak / unobserved; holes listed |
| export | existing formats + provenance in report and as PLY vertex attribute; scale status explicit |

## 6. Phase 2 — live guidance on the phone
Only after Phase 1 works. Asynchronous segmentation (EdgeTAM Core ML; benchmark full pipeline
on the user's phone, show mask age), lightweight object-frame tracking (masked depth ICP +
features; frozen on loss, relocalise against keyframes), coarse preview (surfel/TSDF, voxel
size ≠ accuracy), coverage as a *heuristic* direction map, "show this side" and "change grip"
prompts. Grip changes: overlapping segments, cross-segment registration verified, else kept as
separate components. TrueDepth "selfie" mode becomes attractive here (user sees the preview).

## 7. Phase 3 — the "second model" and extras
The user's correcting model becomes three layers:
1. **Immutable observations** (bundle).
2. **Revisable sensor-supported estimate** (poses + surface; re-optimised when new evidence).
3. **Inferred completion** (separate layer, provenance carried through remeshing).
Consistency checker first (held-out reprojection/depth residuals, contradictory observations)
→ proposes pose/mask corrections, weak plane/cylinder/symmetry regularisation where evidence
supports it, and targeted rescans. Learned completion (e.g. TRELLIS.2 at reduced resolution if
it fits 16 GB, retrieval priors) only for unobserved regions and only if it improves agreement
with held-out observations. Also: static-pass merge (scale sheet + base) after registration,
on-device reconstruction experiments, splatting/neural refinement (2DGS/PGSR) for detail.

## 8. Evaluation (repeat per phase)
Reference objects: 3D-printed part from a known STL, caliper-measured objects, plus Blender
synthetic handheld sequences (rotating object, hand proxy rigidly attached, fixed lights) as
regression tests. Report: registered fraction, loop drift, scale/dimension error, surface
accuracy and completeness (F-score@1/2 mm with **rigid** alignment when scale is claimed),
failure rate, runtime, bundle size/upload time. Synthetic 0.21 mm is a regression reference,
not a handheld target.
