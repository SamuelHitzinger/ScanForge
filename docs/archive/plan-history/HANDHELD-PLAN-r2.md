# ScanForge Handheld Scan — r2 (after research + Astra rounds 1–2)

Changes vs r1 (all 16 round-2 points accepted): no pixel blanking (explicit validity masks
instead); ground-truth-based Phase 0 gates (synthetic + object-mounted reference); ARKit kept
as an E0 comparison; metric eligibility rules; separate metric-RGB-D vs similarity-SfM scale
branches; BundleSDF bring-up timeboxed separately from evaluation; explicit roles for
non-commercial tools; pose back-end output contract; label conflict rules + leakage metric;
bundle v1 timing/representation spec; full bounded upload; Phase 1 ROI tracking + failure
states; provenance from Phase 1; validation/test split for the "second model"; probe app.
Licence: personal non-commercial project → non-commercial research code allowed.

## 1. Goal and supported envelope
Scan a rigid 5–30 cm object by turning it in your hand in front of the phone; output a mesh
that is metric (or explicitly unscaled) with every region labelled by evidence.
- **Supported in Phase 1:** rigid, matte, textured, not strongly symmetric; broad diffuse
  light; phone on a stand; one continuous grip; slow turning; 30–60 s.
- **Out of envelope (warned, never claimed as reliably auto-detected):** low-texture,
  symmetric, glossy, transparent, deformable, thin. Recovery advice: show an asymmetric
  feature, return to a known view, add removable texture/markers, or use the static flows.

## 2. Architecture and frames
- Phone = dependable recorder + capture feedback. PC = reconstruction.
- Frames: object O (virtual static object), camera C, device/world W (display/IMU only).
  Per frame the PC estimates T_CO. ARKit/CoreMotion are never object pose or scale sources.
- Within one grip the hand moves rigidly-ish with the object → leaked hand pixels form
  consistent fake geometry. Hand handling is therefore enforced at every stage (§4).

## 3. Roles of the candidate methods
| Method | Role | When |
|---|---|---|
| Object-masked COLMAP (similarity SfM) | Phase 1 contender A (pose + photogrammetric surface) | E1 |
| BundleSDF (RGB-D tracking + neural SDF) | Phase 1 contender B (metric RGB-D branch); its SDF surface evaluated alongside, not silently discarded | E1, after bring-up |
| MASt3R-SLAM / VGGT (VGGT has COLMAP export + optional BA) | initialisation / recovery for frames A or B fail on; correspondences filtered by validity masks, then re-optimised | E1 secondary |
| FoundationPose | relocalisation / registering later segments once a model exists | Phase 2 (grip changes) |
| 2DGS / PGSR | surface refinement with fixed validated poses and occlusion-aware losses; never a substitute for metric validation | Phase 3 |
| MapAnything | optional initializer challenger | later, if A/B/VGGT insufficient |

**Back-end output contract** (every back-end writes `poses/<backend>/`): frame IDs, T_CO
(4×4, units), `scale_status` (metric / similarity / unknown), component IDs, per-frame
validity flags + diagnostics (inliers, residuals), intrinsics actually used, backend name +
version + config hash, optional geometry (mesh/SDF + its units). Adapter test: the same object
points reproject identically through native output and the exported COLMAP model.

## 4. Labels, masks and hand exclusion
Labels: `object`, `occluder` (hand/other), `uncertain`, `background`.
- Conflict rules: object∩occluder claims, contact bands, and segmenter disagreement →
  `uncertain`. Uncertain pixels never count as geometry or texture evidence.
- **Pose mask** = eroded object; features whose descriptor support overlaps a non-object
  pixel are rejected (support radius from scale of the keypoint).
- **Surface validity mask** = object minus uncertain, transformed with the image
  (undistort/crop) — original RGB is always kept; invalid pixels are excluded by masks, never
  by painting them.
- **Dense:** baseline = stock COLMAP PatchMatch on original images + fusion with validity
  masks + rejection of depth estimates within k px of an occluder/uncertain boundary + source-
  view support check (accepted points must project to valid pixels in their supporting
  views). Documented as a conservative baseline (reduced completeness near fingers). Test
  OpenMVS DensifyPointCloud mask support as an alternative.
- **Texture:** OpenMVS 2.4 `TextureMesh` with `<image>.mask.png` + `--ignore-mask-label`
  (convention and labels tested on the installed binary); faces without a valid source view
  stay untextured. RefineMesh disabled until it passes its own hand-proxy test.
- **Metrics:** hand leakage (occluder pixels/area labelled object, and fake geometry volume
  near the hand proxy) and retained object area, reported separately (not IoU alone).
  Reviewed masks are called *reference annotations*.

## 5. Phase 0 — experiments (probe app + PC scripts, no product UI)
- **Probe app** (CI build + sideload; minimal UI allowed): capability report, format picker,
  record, status, exportable diagnostic bundle (device/iOS/build, formats, actual rates,
  dropped samples, sync stats, thermal state), interrupted-write recovery.
- **E0 sensors/APIs:** rear AVFoundation LiDAR, rear ARKit `sceneDepth` (+confidence), front
  TrueDepth (AVFoundation), unfiltered depth as baseline (temporal smoothing is wrong for a
  rotating object). Repeatable placement protocol: flat target + two objects at 20/30/40/50 cm,
  0°/45°. Measure bias, noise, valid-depth coverage on the object, edge bleeding, RGB sharpness
  incl. minimum focus distance, sync, motion artefacts, thermals. Streaming vs still depth
  resolution noted. Relative-accuracy depth is never an automatic metric anchor. Output: a
  shortlist (≤2 sensor/API/format combos), not the final choice.
- **E1 poses:** evaluation frames frozen before running back-ends.
  - Synthetic: Blender handheld sequences (rotating object, rigidly attached hand proxy in a
    conspicuous colour, fixed lights, rendered depth with iPhone-like noise/smoothing) → true
    rotation/translation errors.
  - Real: object-mounted reference (small ArUco cube/board glued to the object, *masked out of
    all reconstruction inputs*) gives an independent pose estimate per frame; plus loop
    consistency before and after optimisation (named as such, not "accuracy").
  - Clips: 2 supported objects × 3 repeats; low-texture + symmetric clips test *rejection*.
  - Run A (masked COLMAP) and B (BundleSDF) on reference masks and automatic masks.
- **BundleSDF bring-up (separate 1-day timebox):** WSL2/Docker, Blackwell sm_120 needs a
  rebuilt stack (CUDA ≥12.8, matching Torch/Kaolin, extensions). Steps: GPU access →
  extensions run → headless sample tracking → reconstruction + global refinement under 16 GB.
  Pin the working environment. If blocked: "not evaluated — environment blocked", continue.
- **E2 masks:** automatic object+occluder masks (SAM 2.1 video, object prompt + "hand"
  prompt; SAM 3 if available) vs reference annotations: leakage and retained area.
- **E3 scale:** metric branch (B) verified against external dimensions; similarity branch (A)
  fits scale on calibration frames and is evaluated on withheld views/dimensions. Reference
  part measured with calipers (its own manufacturing error separated from reconstruction error).
- **Phase 1 gates (absolute, on frozen frames):** synthetic rotation error ≤1°, translation
  ≤1 mm median; real: ≥90 % of evaluation frames registered in one component, reference-pose
  disagreement ≤1°/≤2 mm median; hand leakage ≤0.5 % of object area and no fake geometry
  >1 mm³ at the hand proxy; surface F-score@1 mm ≥90 % on observable reference surfaces
  (rigid alignment when scale claimed); scale error ≤1 % with reported uncertainty, else
  Phase 1 ships "unscaled + manual scale". Thresholds are reviewed after the first synthetic run.

## 6. Phase 1 — end-to-end slice
### Phone ("Handheld" mode)
- Sensor/API from E0 shortlist + E1/E3 results. One capture API per recording. Locked
  focus/exposure/WB after 2 s settle, stabilisation off.
- Flow: phone on stand → tap object (seeds a Vision `VNTrackObjectRequest` ROI tracker) →
  audible 3-2-1 → "hold upright and still" 2 s → turn one full turn + tilt → stop (≤60 s).
- Feedback (limited, stated as such): ROI in frame, ROI blur / too fast (ROI sharpness +
  flow magnitude, not degrees), distance from depth in ROI. Rear mode: spoken/beep cues because
  the screen faces away.
- Failure states, each preserving data: interrupted (call/background) → bundle closed and
  resumable as partial; low storage (space reserved before start from width×height×bytes×fps
  ×duration) → refuse to start / stop cleanly; thermal serious → stop + keep; target lost →
  pause cue. PC-side states: mask review required, partial reconstruction (components),
  scale failed → unscaled.
- **Bundle v1** (versioned, chunked, checksummed):
  - stable frame IDs; RGB PTS and depth timestamps with clock domain; dropped/missing flags.
  - RGB: HEVC high bitrate (lossy, stated) + its timestamps.
  - Depth: native precision (Float32 or the delivered type, no Float16 conversion) in
    zstd-compressed chunks; units, type (depth/disparity), accuracy (absolute/relative),
    dimensions, invalid-value encoding, confidence map if the API provides one.
  - Calibration: intrinsics with reference dimensions, lens distortion LUTs, rectification
    state, extrinsics RGB↔depth, device orientation, mirroring (front camera).
  - CoreMotion attitude, exposure/ISO/focus per frame; manifest (device, iOS, build, formats).
  - Size: LiDAR 256×192 Float32 30 fps ≈ 5.9 MB/s raw before compression + HEVC; TrueDepth
    640×480 Float32 ≈ 37 MB/s raw → depth subsampled to 15 fps if chosen. Computed per
    format at start.
  - Tests: round-trip decode, mirroring, dropped depth frames, timestamp gaps.
- **Upload:** the complete bounded recording (no subset-first in Phase 1); chunked protocol
  with new `input_type = "handheld"`; job/file IDs persisted for resume after relaunch;
  foreground upload; the phone keeps the archive until the user deletes it (never auto-deleted
  just because a mesh was produced).

### PC pipeline `handheld`
| Stage | What |
|---|---|
| ingest | decode + verify bundle; full sequence; evaluation-independent keyframe selection (object-region sharpness, overlap, baseline, occlusion) with bridge frames, extra frames on demand from the local full sequence |
| masks | SAM 2.1 video object + occluder → labels with conflict rules; review gate (tap correction + propagation) |
| poses | winning back-end(s) per contract; disconnected components kept |
| scale | metric branch: verify vs depth on withheld frames; similarity branch: interior samples, discontinuity/boundary rejection, frame-group bootstrap + systematic floor; threshold → metric or unscaled |
| orient | up from the registered upright keyframe; manual correction in viewer |
| dense | §4 baseline |
| mesh/texture | §4; Poisson fallback disabled for handheld (or its faces marked inferred) |
| provenance | geometry evidence and texture evidence per face (supporting views, angles, residuals) → measured / weak / inferred; unknown space as a coverage sidecar; sidecar tied to the mesh hash; PLY face attributes; STL = geometry only + report |
| export | measured-only mesh by default (holes stay open); optional "closed" mesh with filled faces marked inferred; scale status explicit |

## 7. Phase 2 — live guidance
EdgeTAM (Core ML) asynchronous segmentation with mask age; masked-depth ICP + features for an
object-frame preview (frozen on loss, relocalise to keyframes); coverage as a heuristic
direction map; "show this side"; grip changes as overlapping segments registered via
FoundationPose/feature+geometry checks, else separate components; TrueDepth selfie mode if E0
supports it. Full pipeline benchmarked on the user's phone (sustained, thermal).

## 8. Phase 3 — the "second model"
Layers: immutable recording → revisable estimate (versioned revisions, rollback, cache
invalidation) → inferred completion layer.
- **Consistency checker:** residuals on a validation split (reprojection, depth, mask
  contradictions); reports *ambiguity* between pose, mask and depth faults rather than
  assuming; proposes pose/mask fixes, weak plane/cylinder/symmetry regularisation, targeted
  rescans.
- **Acceptance:** corrections chosen on validation frames, judged on an untouched test split
  or a rescan; completion must not degrade observed-region agreement; hidden geometry stays
  hypothetical (cannot be validated by observations that never saw it).
- Learned completion (TRELLIS.2 at reduced resolution if it fits 16 GB, retrieval priors),
  static-pass merge (scale sheet + base), 2DGS/PGSR refinement.

## 9. Evaluation
Synthetic regression set + real reference objects (calipered, printed reference part
measured), repeats per object. Report: registration, pose error (synthetic) / reference-pose
disagreement (real), loop consistency before/after optimisation, scale + dimension error with
uncertainty, surface accuracy + completeness on observable surfaces (separately from whole
object), hand leakage, failure rate, runtime, bundle size + upload time.

## 10. Build order
1. Probe app + E0 (sensor shortlist). 2. Blender handheld generator + hand proxy. 3. BundleSDF
bring-up (timebox). 4. E1/E2/E3 on PC with scripts. 5. Decide back-end + sensor; freeze gates.
6. Phase 1 phone mode + bundle v1 + PC `handheld` route + provenance. 7. Phase 2, 3.
