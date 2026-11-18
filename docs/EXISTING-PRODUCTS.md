# Existing scanning products, and what ScanForge should take from them

Research of 2026-11-17. It looks at phone apps, Apple Object Capture, desktop photogrammetry,
handheld structured-light scanners and open research methods. For each it asks what we can
adopt for five scenarios: (S1) a stationary object, (S2) part of a larger object, (S3) a very
small object, (S4) a metrology-like surface, (S5) an object turned in the hand or moving.
It builds on [HANDHELD-RESEARCH.md](HANDHELD-RESEARCH.md) and does not repeat it. Our own
state is in [RECONSTRUCTION.md](RECONSTRUCTION.md), [V2-PIPELINE.md](V2-PIPELINE.md),
[CAPTURE-INPUT-QUALITY.md](CAPTURE-INPUT-QUALITY.md) and
[PRINT-BENCHMARK.md](PRINT-BENCHMARK.md).

**How to read it.** A plain statement with a link is documented by that source. **Inference**
marks our own reasoning. Nothing here describes a vendor's proprietary internals beyond what
the vendor publishes. Several vendor pages could not be fetched in full; where a figure comes
from a secondary source this is said. Accuracy figures from different studies use different
objects, references and statistics, so they are not directly comparable.

## Summary

- No independent small-object *surface* test of the phone apps was found. What exists:
  - room-scale target tests (decimetres);
  - caliper checks of Object Capture, which reached 0.47 mm on an independently checked width
    after scaling by the object's length.

  Our 0.2–0.5 mm is a synthetic surface median, a different quantity. It cannot rank us
  against these products. That comparison is missing, and the printed benchmark plus R4 would
  supply it.
- The products that claim 0.02–0.1 mm (Artec, EinScan, Creality Raptor, Hexagon) document how
  they control the measurement, not clever fusion:
  - projected light or laser for texture;
  - markers or a reference field for global registration;
  - turntable and flip workflows;
  - calibrated artefacts for verification.

  An independent test found two consumer scanners at 0.66–1.57 mm std, against 0.05–0.13 mm
  for the high-end systems, even though the consumer ones were used with calibration, a
  turntable and targets (Kersten et al. 2026, below). That robustness, not the spec sheet,
  separates them.
- **Our biggest measured error source on a full turn is the pose solve**: true poses take the
  median from 0.46 to 0.11 mm (RECONSTRUCTION.md, "Board removed; which input causes the
  error"). That oracle also substitutes the true metric scale, so it does not isolate pose
  error completely. **Our largest observed discrepancy on real objects is size**: +2–3 % on the duck. This is
  measured against another phone scan, not physical truth. It is mostly the fat outline shape,
  plus a LiDAR unit that has never been checked against calipers. Both are
  the things the accurate products control explicitly, through markers, scale bars and
  calibration.
- **Our phone can record 4032×3024 at 30 fps together with LiDAR depth**, not only 1920×1440.
  This comes from the phone's own recorded format inventory. That is 2.1× the linear
  resolution on the object, with no change to the rest of the capture model.

## 1. Comparison table

S1–S5 as above. "Usable" means usable by us: an open SDK or API, open-source code, a paper,
or only ideas.

| Product | Method (documented) | Capture | Scenarios served | Accuracy (published / independent) | Usable by us | Licence / price |
|---|---|---|---|---|---|---|
| **Magiscan** (Magiscan Inc.) | Photo scans processed on the vendor's backend; LiDAR point cloud on device; RoomPlan; "Auto AI Rescue" of failed scans; text-to-3D ([App Store](https://apps.apple.com/us/app/-/id1617601717)) | Photos with an "object camera" that isolates the subject; pre-upload quality check | S1 | None published | Ideas only (quality gate before processing) | Subscription or scan packs (App Store) |
| **3d Scanner App** (Laan Labs) | Modes: LiDAR, TrueDepth, RoomPlan, Photo Mode = Apple Object Capture on device (iOS 17.1+) ([App Store](https://apps.apple.com/us/app/-/id1419913995)) | Live LiDAR meshing; photo capture; raw-data export | S1, S2 (rooms) | iPhone 12 Pro LiDAR: about ±1 cm for objects > 10 cm ([Luetzenburg et al. 2021](https://www.nature.com/articles/s41598-021-01763-9)) | Ideas; raw export | Freemium subscription |
| **KIRI Engine** | Cloud. Photo Scan (photogrammetry); Featureless Object Scan (neural surface, from 2023); 3DGS Scan with mesh (3DGS-to-Mesh 2.0) ([API](https://www.kiriengine.app/api), [featureless mode](https://www.kiriengine.app/blog/announcement/kiri-engine-revolutionizes-3d-scanning-featureless-object-mode)) | Video or photos; three orbits at different heights; object must stay still; **turntables explicitly do not work for 3DGS** ([guide](https://www.kiriengine.app/blog/how-to-capture-3d-gaussian-splats-kiri-engine)) | S1 | Room-scale test (iPhone 12 Pro): 194 mm target RMSE, 24.5 % of targets matched ([Abdelghany et al., ISPRS 2026](https://isprs-archives.copernicus.org/articles/XLIX-M-1-2026/1/2026/)) | Paid API in testing ($1 per call); ideas | Free tier; Pro about $80/year |
| **Polycam** | LiDAR mode, Photo mode (Object Mode), Room, splats (cloud); engine not documented | Object Mode: Timer Mode for turntables; "Object Masking" when the object moved; chalk spray for featureless or reflective objects ([Object Mode](https://learn.poly.cam/hc/en-us/articles/27425185907348-How-to-Use-Object-Mode)); about 70 % overlap ([small objects](https://learn.poly.cam/hc/en-us/articles/37064519912724-Scanning-Small-Objects-in-Object-Mode)) | S1, S2 | Vendor: about ±½ in. indoors (help page, read via snippet). ISPRS 2026: 96.7 mm room RMSE | Ideas | Freemium |
| **Scaniverse** (Niantic Spatial) | On-device Gaussian splats; cloud reconstruction to splat and mesh ([App Store](https://apps.apple.com/us/app/-/id1541433223)) | Video; warns past 180 s | S1, S2 | Museum instrument of about 0.2×0.3 m: 1.8 / 1.7 mm dimensional RMSE ([Yanchuk et al. 2026](https://geodetski-vestnik.com/arhiv/70/1/47_Yanchuk.pdf)). The paper also cites about 15 mm on about 1 m boxes from Vipavec & Kregar 2024 | [SPZ](https://github.com/nianticlabs/spz) splat format (MIT) | Free app; paid cloud |
| **RealityScan mobile 1.8** (Epic) | Photogrammetry; processing location not stated in the docs read | Object Mode with automatic background removal: **the object may be flipped or moved, but must stay rigid**; AR guidance point cloud of where photos were taken; focus peaking; interval timer for turntables ([1.8 notes](https://dev.epicgames.com/documentation/realityscan-mobile/realityscan-mobile-1-8)) | S1 | None published | Ideas | Free. The current EULA §4.2 makes training on scan data opt-in; a 2025 report had said opt-out ([EULA](https://www.realityscan.com/eula-mobile)) |
| **Luma AI** | NeRF and splat capture; capture app no longer developed ([Radiance Fields](https://radiancefields.com/luma-ai-to-sunset-flythroughs-on-january-1-2026)) | Video | (appearance only) | None | Nothing | n/a |
| **Apple Object Capture**: PhotogrammetrySession | Photogrammetry; inputs are image, object mask, depth (for scale), gravity, metadata; **no pose or intrinsics input** ([PhotogrammetrySample](https://developer.apple.com/documentation/realitykit/photogrammetrysample), [DTS answer](https://developer.apple.com/forums/thread/840946)). LiDAR helps low-texture objects ([WWDC23](https://developer.apple.com/videos/play/wwdc2023/10191/)) | Folder of images or sample sequence | S1, S2 (area mode) | Via PhotoCatch on museum objects: 1.48 / 1.9 mm (width / length) caliper discrepancy with a 2.8 mm scale reference. Scaled by the object's length: 0.23 mm on that length, which set the scale, and 0.47 mm on the independently checked width ([PLOS ONE 2024](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0314560)) | **Not usable**: macOS, or iOS 17+ on LiDAR devices at "reduced" detail only; no Windows | Free with Apple platforms |
| **Apple Object Capture**: ObjectCaptureSession (iOS guided capture) | On device: guided capture; reconstruction at "reduced" detail on iPhone, medium/full/raw only on a Mac (WWDC23) | Auto bounding box; capture dial per pass; three passes; `beginNewScanPassAfterFlip()`; feedback `movingTooFast`, `objectTooClose/Far`, `objectNotFlippable` (low-texture objects), `environmentTooDark` ([feedback enum](https://developer.apple.com/documentation/realitykit/objectcapturesession/feedback-swift.enum)); area mode skips detection ([WWDC24](https://developer.apple.com/videos/play/wwdc2024/10107/)) | S1, S2 | As above | The UX is a template. Apple's data-loading API (`PhotogrammetrySample(contentsOf:)`, WWDC24) exposes depth, mask and read-only camera transform and intrinsics on Apple platforms, for custom pipelines | Public API |
| **RealityScan 2.x desktop** (ex-RealityCapture) | Photogrammetry; AI masking (`generateAIMasks` on the CLI); better alignment of low-feature objects; Quality Analysis coverage heatmap; COLMAP import and export (2.1.1) ([release notes](https://dev.epicgames.com/documentation/en-us/realityscan/release-notes), [CLI](https://dev.epicgames.com/documentation/realityscan/project-and-image-commands)) | Any images; markers (circular codes, AprilTag, at least 100 px wide) ([detect markers](https://rshelp.capturingreality.com/en-US/tools/detectmarkers.htm)); Define Distance scale ([scaling](https://rshelp.capturingreality.com/en-US/tutorials/scaling.htm)); top and bottom halves via masks and locked component poses ([Epic staff](https://forums.unrealengine.com/t/save-alignment-data-when-exporting-masks-to-combine-a-top-and-bottom-set/1347943)) | S1, S2, S3, S4 | No controlled figures found | **Runs on our PC** (Windows + CUDA); closed source; CLI | Free under $1M revenue |
| **Agisoft Metashape** | Photogrammetry; coded targets, scale bars, AI masking (2.2), chunk alignment of flipped halves ([compare](https://www.agisoft.com/features/compare/)) | Any images | S1–S4 | Nasal-cast study: Metashape better than Meshroom and Polycam, 3DF Zephyr median 0.057 mm ([PubMed](https://pubmed.ncbi.nlm.nih.gov/37748996/), abstract) | Paid; Python API in Pro only ([API PDF](https://www.agisoft.com/pdf/metashape_python_api_2_2_3.pdf)) | About $179 Standard, $3,499 Pro |
| **Meshroom / AliceVision** | Open photogrammetry; 2025.1: plugins, segmentation plugin, LiDAR meshing node ([release](https://github.com/alicevision/Meshroom/releases/tag/v2025.1.0)) | Any images | S1 | Less precise than Metashape in the same cast study | Open source | MPL-2.0 |
| **Revopoint** POP 3 Plus, MIRACO, INSPIRE, MetroX | NIR structured light (POP), laser lines (MetroX); feature, marker and global-marker tracking; turntable and 200 markers in the box ([All3DP](https://all3dp.com/4/revopoint-launches-pop-3-plus-3d-scanner/)) | Handheld or turntable; 150–400 mm | S1, S3, S4 | Claim 0.08 mm single frame. **Independent: POP 3 Plus std 0.66–1.26 mm, max ±7.6 / ±15.3 mm; MetroX std 0.10–1.57 mm** against ATOS 5 ([Kersten et al., ISPRS 2026](https://isprs-archives.copernicus.org/articles/XLIX-B1-2026/263/2026/isprs-archives-XLIX-B1-2026-263-2026.pdf)) | SDK paid, about $2,000 ([forum](https://forum.revopoint3d.com/t/is-there-any-sdk-or-api/2410)) | About $400–1,000 |
| **Creality** Otter, Raptor, Ferret | Otter: NIR structured light; marker, geometry or texture tracking; min object 10 mm. Raptor: 7 blue laser lines, marker-only; min object 5 mm ([Creality](https://store.creality.com/de/blogs/tutorial/creality-cr-scan-serie-parameterubersicht)) | Handheld or turntable | S3, S4 | Claim 0.02 mm (Otter at 60 mm, Raptor at 100 mm); no independent test found | Ideas | Consumer |
| **Shining 3D** EinScan H2, EinStar, EinStar Vega | Structured light (LED or IR); feature, hybrid, texture and global-marker alignment ([distributor](https://www.laserscanning-europe.com/en/node/916)) | Handheld, turntable | S1, S3, S4 | Vendor: EinStar's "0.1 mm" is resolution, not accuracy; Pro and H series tested to VDI/VDE 2634 ([Einstar](https://global.einstar.com/blogs/news/the-accuracy-of-einstar-what-you-really-need-to-know)) | Ideas | About $1,000–5,000 |
| **Artec** Space Spider, Eva, Leo, Point | Blue or white structured light with hybrid geometry and texture tracking (Spider, Eva); blue laser, target-based (Point) ([Point leaflet](https://cdn.goengineer.com/1.0_artec_point_leaflet__print_.pdf)) | Handheld | S2, S3, S4 | Spider claim 0.05 mm; Point 0.02 mm, volumetric 0.015 + 0.035 mm/m | Scanning SDK free to download, closed ([Artec](https://www.artec3d.com/news/artec-scanning-sdk-2-0-released)) | $20,000–35,000 |
| **2DGS / PGSR / GOF / MILo** | Gaussian splats with a surface constraint. DTU chamfer: 2DGS about 0.80, GOF 0.74, MILo 0.68, PGSR 0.53 in the paper and 0.47 with code v1.0 ([PGSR](https://github.com/zju3dv/PGSR), [MILo](https://arxiv.org/abs/2506.24096), [QGS table](https://arxiv.org/abs/2411.16392)) | Posed images (COLMAP) | S1, S2, S4 | DTU benchmark only | Code; Inria-derived research licences (fine for non-commercial); Linux-first | Research |
| **NeuS / NeuS2 / Neuralangelo** | Neural SDF; takes object masks natively. NeuS2 runs in minutes, Neuralangelo in hours ([NeuS2](https://github.com/19reborn/NeuS2), [Neuralangelo](https://github.com/NVlabs/neuralangelo)) | Posed images and masks | S1, S5 | DTU about 0.6–0.8 | Code; NVIDIA non-commercial | Research |
| **VGGT / MASt3R / MapAnything / Depth Anything 3** | Feed-forward poses and depth. MapAnything accepts intrinsics, poses and metric depth as inputs ([paper](https://arxiv.org/abs/2509.13414)) | Images at about 518 px | Fallback initialisation | Not sub-pixel; no small-object benchmark | Code. MapAnything and DA3-BASE have Apache checkpoints ([MapAnything Apache](https://huggingface.co/facebook/map-anything-apache), [DA3](https://arxiv.org/abs/2511.10647)) | Mixed |
| **BundleSDF / FoundationPose / HOLD** | In-hand RGB-D tracking plus neural SDF (BundleSDF); model-based pose (FoundationPose); hand and object from RGB (HOLD) ([BundleSDF](https://github.com/NVlabs/BundleSDF), [HOLD](https://github.com/zc-alexfan/hold)) | RGB-D with masks; RGB (HOLD) | S5 | HO3D / YCBInEOAT benchmarks | Code. NVIDIA non-commercial; HOLD MIT. Our BundleSDF route gave a poor mesh | Research |
| **COLMAP 4.x** | Incremental and built-in global mapper (GLOMAP); GPU bundle adjustment (4.1); LoMa matching (4.2) ([releases](https://github.com/colmap/colmap/releases)) | Any images | All | n/a | We already run 4.2 (incremental) | BSD |

## 2. Per scenario

### S1: stationary object, phone walks round it

**What the best products do.**
- Apple guides the capture:
  - three passes at different heights, each with a capture dial that fills up;
  - live feedback for moving too fast, too close or too far, and too dark;
  - automatic bounding-box detection;
  - a flip pass when the object has texture, processed together with the others
    ([WWDC23](https://developer.apple.com/videos/play/wwdc2023/10191/),
    [WWDC21](https://developer.apple.com/videos/play/wwdc2021/10076/)).
- When the object has little texture, Apple tells you not to flip it (`objectNotFlippable`).
  Capture from more heights instead.
- RealityScan desktop shows a coverage heatmap of areas that need more images. RealityScan
  mobile overlays the shot positions live.
- Polycam and RealityScan both mask the object so that it can be moved or flipped between
  shots.
- Handheld scanners combine a turntable with a flip, then merge the two scans on markers or
  geometry.

**What we do.**
- Poses come from object plus room, chosen from the gyro.
- Stereo is refused on real standing ducks: the depth disagrees with the SfM points, the
  object is dark, the background is a white sheet, and the views are far away.
- The underside stays open, and joining a second recording is listed as not built.
- The app gives no coverage guidance beyond the tap and lock.

**Gap.**
- The underside, and two-pass merging.
- Coverage guidance during capture.
- Low-texture, glossy and dark objects, which fail where the products tell the user to spray,
  polarise or change lighting.

**Ideas.**
- A flip pass solved jointly with the first. Inference: our in-hand route already poses from
  object pixels alone, so both recordings can enter one joint solve. Their relation must still
  be established by matches across the passes, not assumed. This is the same idea as Apple
  processing flipped passes together.
- Pass-based guidance.
- A capture protocol for glossy objects (polariser or spray).
- Recording at 4032×3024 (R7, R5, R1, R2).

### S2: part of a larger object (a car part, a wall detail)

**What the best products do.**
- Apple's area mode skips object detection and captures a 2.5D surface
  ([WWDC24](https://developer.apple.com/videos/play/wwdc2024/10107/)).
- Polycam uses LiDAR mode for overall shape and photo mode for detail
  ([large objects](https://learn.poly.cam/hc/en-us/articles/30549135578388-How-to-Capture-a-Large-Objects-in-Polycam)).
- Handheld scanners stick reference markers on large parts for global registration. With a
  marker reference field, the Hexagon MARVELSCAN reached 0.08–0.13 mm std (Kersten 2026).

**What we do.**
- Nothing dedicated. The pipeline reconstructs a segment bounded by its outlines.
- A region of a continuous surface has no outline: the mask edge is wherever the user's
  region ends. So the visual hull and the outline guard do not apply.
- The scene path produces 4 mm "context geometry" (RECONSTRUCTION.md, "Limits").

**Gap.** This is the largest functional gap: this scenario is not served at all.

**Ideas.**
- Inference: a surface-patch mode.
  - Poses come from all static pixels (the scene route).
  - The user picks a region of interest.
  - Stereo is fused at fine voxels inside the region, with no hull carving and with mask edges
    treated as "unknown", not "empty".
  - Optional stick-on markers for long parts.
- See R8.

### S3: very small object (a few cm or less)

**What the best products do.**
- Dedicated scanners state minimum object sizes: Creality Raptor 5 mm and Otter 10 mm, at
  working distances from 150 mm and 110 mm; Revopoint POP 3 from 150 mm.
- Apple's advice is to fill the frame and use the highest resolution.
- Photogrammetry practice for small objects:
  - a turntable with 1–3° steps;
  - a light tent;
  - flipping the object;
  - focus stacking (PLOS ONE 2024; Apple).
- The iPhone's ultra-wide camera focuses at about 2 cm (measured on the 13 Pro,
  [lux](https://lux.camera/iphone-macro-camera-a-big-day-for-small-things/)).
- But ARKit cannot be configured to use it, and there is no supported way to take ultra-wide
  stills while ARKit runs
  ([Apple forum](https://developer.apple.com/forums/thread/831657),
  [forum](https://developer.apple.com/forums/thread/769604)).
- LiDAR is poor on small parts. Łabędź et al. 2022 found up to 50 % of LiDAR points unaligned
  on small, complex objects ([Sensors](https://www.mdpi.com/1424-8220/22/21/8504)).

**What we do.**
- 1× lens at 1920×1440.
- Our phone reports a minimum focus distance of **200 mm** for the wide camera with LiDAR
  (`capabilities.json`). A 3 cm object at 200 mm fills about a tenth of the frame width: about
  200 px across at 1920 (inference from the field of view).
- Scale comes from LiDAR, which is weakest exactly here.

**Gap.**
- Pixels on the object.
- A scale source that does not depend on LiDAR at close range.

**Ideas.**
- 4032×3024 video, which has the same depth pairing.
- 48 MP stills: 8064×6048 is listed for the LiDAR format on our phone.
- A turntable on a tripod.
- A printed scale reference.
- An ultra-wide macro experiment outside the LiDAR path (R2, R9, R1, R3).

### S4: metrology-like, sub-millimetre surface

**What the best products do.**
- The accurate scanners control texture (projected light), global registration (markers or a
  reference field) and verification (VDI/VDE 2634 artefacts: sphere form, sphere spacing,
  flatness at several positions)
  ([VDI/VDE 2634 Part 2 contents](https://www.vdi.de/fileadmin/pages/vdi_de/redakteure/richtlinien/inhaltsverzeichnisse/1907673.pdf)).
- Shining 3D separates single-frame figures from "accuracy of aligned data".
- The independent test (Kersten 2026) shows why that matters. Two consumer scanners claiming
  about 0.05–0.1 mm single-frame accuracy reached 0.66–1.57 mm std, although they were used
  with calibration, a turntable and targets. The high-end systems (a marker reference field, and
  a laser on a measuring arm) reached 0.05–0.13 mm std. A markerless consumer scanner (Moose)
  came close to them on some objects.
- In photogrammetry, scale is set by a measured scale bar or a defined distance (RealityScan,
  Metashape). PLOS ONE 2024: scaled by a 2.8 mm reference, the caliper discrepancies were
  1.48 / 1.9 mm. Scaled by the object's own length, the independently checked width was off by
  0.47 mm. That argues for testing a long reference; it does not prove a universal rule.

**What we do.**
- Scale comes from LiDAR alone: 1.6 % per-frame spread, 0.3 % standard error, and a 0.8 % drift
  with distance that hints at an offset. There is no caliper check of a real scan
  (RECONSTRUCTION.md, "Limits").
- The printed benchmark exists, but per-feature scoring (sphere and plane fits) is not written.
- The printed ChArUco board was removed: on the one real print it never posed precisely
  enough.

**Gap.**
- An unverified absolute scale. A 1 % error is 1 mm on a 100 mm object, more than our surface
  error.
- No form metrics.
- Global pose error, the largest error on a full turn.

**Ideas.**
- Calibrate the LiDAR unit per phone against a caliper-measured print.
- An optional printed scale reference for accuracy captures.
- VDI/VDE-style metrics in the scorer.
- A turntable and higher resolution for pose accuracy.
- Polarised light or matte spray (R0, R3, R2, R6, R1).

### S5: in-hand or moving object

**What the best products do.**
- No commercial product found reconstructs an object while it is turned continuously in the
  hand. They all require it to be rigid and still within a pass:
  - Apple, RealityScan and Polycam let you move or flip it *between* shots or passes, with
    masking;
  - KIRI requires a stationary subject;
  - Luma reports artefacts from moving objects.
- Handheld scanners move the scanner, not the object, or use a turntable.
- The research systems are the only ones that track a hand-held object:
  - BundleSDF and FoundationPose (RGB-D with masks, NVIDIA non-commercial);
  - HOLD (MIT, RGB, hand and object together).

**What we do.**
- This is our main route. Poses come from the object's own pixels; SAM2.1 masks the object,
  with the hand as an occluder; there are a second pass for dropped views and an outline
  consensus.
- Weaknesses: stereo fills about 10 % of each view because views are about 15° apart, fingers
  sometimes enter the mask, and hollows are weak.

**Gap.**
- Inference: in this scenario we are ahead of the consumer products, which avoid it.
- The cost of continuous turning shows up as masks (fingers), blur, and sparse,
  widely separated views for stereo.

**Ideas.**
- Inference: offer "place, shoot a pass, flip, shoot a pass" (RealityScan mobile Object Mode)
  and a turntable as more accurate alternatives to continuous turning. Keep continuous turning
  as the convenient route.
- Polarised light against gloss.
- Higher resolution (R1, R2, R5).

## 3. Prioritised recommendations

Ranked by expected benefit over effort. Every item is an **experiment that has to earn
adoption** against the printed benchmark, as earlier changes had to (RECONSTRUCTION.md,
"Measured and not adopted", "Removed: four features that did not help"). None of them is a
promised improvement.

The ranking was challenged by Astra (GPT-6 Astra), who ranked independently before seeing
it. Its corrections are in:
- the scale correction was overstated;
- the oracle also swaps the scale;
- cheap capture guidance belongs ahead of live coverage;
- S2 was ranked too low;
- every pairing of a product idea with a past rejection is now named.

Effort: L = days, M = one to two weeks, H = longer, with new dependencies.

| # | Change | Stage | Scenarios | Effort | Risk |
|---|---|---|---|---|---|
| R0 | Print, inspect and score the benchmark per feature (prerequisite) | evaluation | all | M | print error read as scan error |
| R1 | Capture-light protocol (diffuse light, then polariser, coating separately) and a stop-and-shoot / turntable trial | capture practice, app timer | S1, S3, S4, S5 | L | less light means more noise or blur |
| R2 | Record 4032×3024 at 30 fps with LiDAR depth (A/B trial) | app format choice; SfM, stereo | S1, S3, S4, S5 | M | throughput, heat, noise, rolling shutter, runtime |
| R3 | Diagnose the scale; optional measured-distance scaling | `scale.py`, app option | S1–S4 (S5 if the reference is rigid with the object) | L–M | shape distortion mistaken for scale |
| R4 | Desktop RealityScan 2.x as an external baseline | evaluation only | S1, S3, S4 | L | its licence; a comparator, not truth |
| R5 | Cheap capture guidance: speed and blur, distance, light, multi-height passes | app | S1, S5 (S2) | L–M | in hand the gyro cannot see the object turn |
| R6 | Pose audit (intrinsics, rolling shutter, timing) and GPU bundle adjustment | SfM | all | M | consistent wrong poses |
| R7 | Flip: a second recording solved together with the first, verified | ingest, SfM, fusion | S1, S3, S4 | M | symmetric or low-texture objects misalign |
| R8 | Surface-patch mode for part of a larger object | new route: scene poses, ROI fusion | S2 | M–H | the ROI border becomes false geometry |
| R9 | 48 MP stills, then an ultra-wide macro experiment | app, ingest, calibration | S3, S4 | H | no video tracking, scale, distortion |
| R10 | Gaussian or neural surface inside the outline bound | reconstruction | S1, S5 | H | photometric surface is not measurement |
| R11 | Deferred: feed-forward fallback, a rotating marker mat | SfM | S1, S3 | M | see below |

### R0. Print, inspect and score the benchmark per feature (prerequisite)

**What.**
- Start with isolating objects rather than the composites, which diagnose less cleanly:
  `ball_bar`, `step_gauge`, `angle_block`, `groove_fan`, `smooth_blob`, `relief_tile`,
  `undercut_cap`.
- Measure each print against `inspection_sheet.csv`.
- Write the per-feature scorer that PRINT-BENCHMARK.md says is missing. Its metrics follow
  VDI/VDE 2634 Part 2:
  - sphere form (probing error);
  - sphere-centre spacing (length);
  - plane flatness and angles;
  - step heights;
  - hole depth.
- Report mean, std, p90 and **max** per object, as Kersten et al. 2026 do. Maxima expose drift
  and seams that means hide.
- Keep repeatability (three recordings) apart from the CAD discrepancy.
- Count absent features as absent.

**Why.**
- Vendors quote single-frame figures. The independent test found two consumer scanners at
  0.66–1.57 mm std against claims of about 0.05–0.1 mm (Kersten 2026), so we must not fall for
  the same confusion. Maxima need care: on one object the high-end systems had large extremes
  too.
- Sphere spacing tests length, not scale alone: pose and fusion distortion also change it.
- Calipers check dimensions, not dense surface form.

**Proof.** This is the measuring instrument for everything below.

### R1. Capture-light protocol and a stop-and-shoot / turntable trial

**What.** A written capture protocol, tested one factor at a time:
1. Diffuse, bright light first. The standing duck's stereo failed with the object at median
   grey 20 of 255 against a white sheet (RECONSTRUCTION.md, "Why stereo is refused or thin").
2. Then a cross-polariser: film on the lamp and a polarising clip on the 1× lens.
3. Then, separately, a removable matte coating, for test objects only.

Then a capture trial of two kinds:
- Stop-and-shoot: place the object, record a pass, turn or flip it, record again.
- A turntable on a tripod, with an app interval option.

**Products.**
- Apple advises diffuse light and AE/AF lock, and warns against reflective objects
  ([capture guide](https://developer.apple.com/documentation/realitykit/capturing-photographs-for-realitykit-object-capture)).
- Polycam suggests chalk spray for featureless or reflective objects.
- Polycam Timer Mode and the RealityScan interval timer exist for turntables.
- Revopoint ships a turntable in the box.
- KIRI warns that motion blur is the most common failure.

**Caveats (Astra).**
- Polarisation costs light.
- A coating changes the measured surface and can erase fine relief.
- A tripod removes camera shake, not the blur of a turning object.
- Uniform 1–3° steps help only if view selection keeps close neighbours. Do not quietly revive
  dense time-partner stereo, which was removed on 2026-11-16.

**Proof.**
- `smooth_blob` and `rock` (plain and speckled), plus a glossy or dark print of one composite.
- Score stereo fill, the stereo agreement figure (`point_agreement`), F@1 and size error.
- Light-only, polariser-only and coating as separate arms, with blur and noise held comparable.

### R2. Record 4032×3024 at 30 fps with LiDAR depth (A/B trial)

**What.**
- The phone's own format inventory (`capabilities.json`, 2026-11-08 recording) lists, for
  the rear LiDAR depth camera, an unbinned 4032×3024 RGB format at up to 30 fps paired with
  320×240 depth at 30 fps. That is 2.1× the linear resolution of today's 1920×1440.
- Server side:
  - SAM2 on downscaled frames;
  - features and PatchMatch at full resolution on object crops.

**Products.** Apple: "shoot at the highest resolution, with the object filling the frame".

**Why.**
- Inference: more pixels on the object can help pose precision, outline precision (the
  outline maps are 960 px wide) and small objects.

**Caveats.**
- Feature crops enlarged 2.1× gave more features but did not connect distant views
  (RECONSTRUCTION.md, "Measured and not adopted"). That weakens, but does not reject, native
  resolution.
- Untested:
  - whether the HEVC encoder sustains 12 MP at 30 fps without drops or heat;
  - the noise of the unbinned readout in low light;
  - a longer rolling-shutter readout;
  - four times the storage;
  - longer stereo.

**Proof.**
- A/B recordings of the same print under the same light, in random order: depth cadence,
  registered and trusted views, ball_bar form, feature recovery on `relief_tile`, and runtime.
- Measure physical feature recovery, not reprojection error alone.

### R3. Diagnose the scale; optional measured-distance scaling

**What.**
- First diagnose, not correct. On held-out prints, distances and sessions, compare three
  models:
  - no correction;
  - a constant factor;
  - a distance-dependent factor.
- Adopt a correction only if it holds on held-out lengths.
- Then, as an option for accuracy captures, a measured distance, either:
  - a user-entered caliper dimension; or
  - a printed scale bar whose length (measured with calipers) spans most of the object.

**Products and evidence.**
- RealityScan Define Distance and Metashape scale bars set scale this way.
- VDI/VDE 2634 sphere spacing tests length.
- PLOS ONE 2024: the discrepancy was 1.48 mm on width with a 2.8 mm reference. Scaled by the
  object's length, it was 0.47 mm on the independently checked width (0.23 mm on the length that
  set the scale).

**Why.** LiDAR scale today shows:
- a 1.6 % per-frame spread;
- a 0.8 % drift between 19 and 22 cm;
- in synthetic tests, a sensor unit 0.8 % off.

A 1 % error is 1 mm on a 100 mm object.

**Caveats (Astra).**
- The real offset is not established, and a fitted factor can absorb pose or surface errors.
- A scale bar still needs good reconstruction geometry: only a distance is needed, not a pose,
  but this is the same family as the removed board.
- Never validate on the length that set the scale.
- In hand, the reference must stay rigid with the object.

**Proof.** `step_gauge` length, `ball_bar` spacing and `angle_block` edges, on lengths not
used for scaling, with the print's own uncertainty propagated.

### R4. Desktop RealityScan 2.x as an external baseline

**What.**
- Feed the same frames, and our masks or its AI masks, to RealityScan 2.x on the PC. It runs
  on Windows with CUDA, has a CLI, and imports and exports COLMAP (2.1.1).
- Run both:
  - an independent end-to-end reconstruction;
  - if possible, a common-pose run.
- Score both with `compare_models.py`.

**Why.**
- It separates "the capture is the limit" from "our pipeline is the limit" at almost no
  engineering cost.
- It may show where its alignment of low-feature objects beats ours.

**Caveats.**
- One commercial result is a comparator, not ground truth.
- Check the EULA for personal use: it is free under $1M revenue per
  [CG Channel](https://www.cgchannel.com/2025/06/epic-games-releases-realityscan-2-0-and-realityscan-mobile-1-7/).
- It never becomes a dependency.

**Proof.** The same recordings through both, scored per feature (R0).

### R5. Cheap capture guidance

**What.** Guidance that needs no live object pose:
- moving too fast, from gyro rate and a blur estimate;
- too close: the wide camera's minimum focus distance reads 200 mm on our phone;
- too far, from the object box size;
- too dark;
- an instruction for three passes at different heights (standing) or three tilts of the
  object (in hand).

Live object-relative coverage (Apple's capture dial, RealityScan's AR overlay) comes later. In
hand it needs a live object pose, which the app's experimental live ICP/coverage model does
not yet provide reliably.

**Products.** Apple's feedback enum (`movingTooFast`, `objectTooClose`, `objectTooFar`,
`environmentTooDark`) and its three passes; KIRI's three orbits; RealityScan's focus peaking.

**Caveats.** Distance guidance rests on calibration assumptions still awaiting device
validation (CAPTURE-INPUT-QUALITY.md, build14 follow-up).

**Proof.** Repeated user captures of `open_cup` and `undercut_cap` with and without guidance:
regional completeness per octant (`gt_eval`), and the share of blurred frames.

### R6. Pose audit and GPU bundle adjustment

**What.**
- Audit what pose accuracy depends on:
  - intrinsics and the lens model per format;
  - rolling shutter (listed in "Ideas not yet adopted");
  - frame timing.
- Then try COLMAP's GPU bundle adjustment (Caspar, added in 4.1, often 1–2 orders faster than
  the Ceres CUDA backend per the [release notes](https://github.com/colmap/colmap/releases))
  on the **incremental** mapper we already run (COLMAP 4.2.1).
- The global mapper (GLOMAP, built in) is a separate experiment: it changes behaviour, not
  just speed.
- Keep exhaustive matching. Sequential matching registered views at wrong poses
  (RECONSTRUCTION.md, "Measured and not adopted").

**Why.** The pose solve is the largest error on a full turn (oracle ablation), and 27 of the
78 minutes.

**Proof.**
- Synthetic oracle cases: pose ADD and surface median/p90, with scale controlled.
- Then `keyed_prism` (symmetry trap) and `rock`.
- Track time and failure count.

### R7. Flip: a second recording solved together with the first

**What.**
- The app records a second pass of the same project after the object is turned over. It
  already groups passes by project UUID; a pass shares no pose gauge
  (CAPTURE-INPUT-QUALITY.md).
- The server ingests both passes into one object-pixel solve.

**Products.** Apple processes flipped passes together; RealityScan locks component poses for
top and bottom halves; Revopoint and EinScan merge turntable scans.

**Why.** This closes the underside of standing objects, which RECONSTRUCTION.md lists as open
("Limits"; joining two models is under "Ideas not yet adopted").

**Caveats.** The shared object frame is an outcome to establish, not an assumption:
- the joint solve can split into components or lock onto a symmetric misfit;
- Apple says not to flip low-texture objects (`objectNotFlippable`);
- A community manual reports, as an unverified working hypothesis, that Metashape's chunk
  alignment fails on symmetric turntable scenes
  ([page](https://photogrammetrycommunity.github.io/metashape-expert-manual/workflow/alignment/alignchunks-symmetric-scene-failure/)).

So the solve needs:
- overlap on asymmetric surface;
- calibration kept separate per pass;
- an alignment check that refuses ambiguous joins.

**Proof.** `undercut_cap` and an asymmetric composite: underside accuracy and seam displacement,
not watertightness. Also `revolve_vase` and `keyed_prism` as traps, which should be refused or
solved correctly.

### R8. Surface-patch mode for part of a larger object (S2)

**What.** A route for a region of a continuous surface:
- poses from everything static (the scene route);
- a region of interest the user picks;
- PatchMatch fused at fine voxels inside it;
- no hull carving, and mask edges treated as unknown, not empty;
- open borders in the output, with the support class shown.

**Products.** Apple area mode; Polycam LiDAR for overall shape and photo mode for detail;
markers on large parts with scanners.

**Why.** S2 is the one scenario with no fitting output today: the scene path is 4 mm context
geometry.

**Proof.** `relief_tile` and `chirp_wall` mounted on a larger textured board, scored only
inside the observed region: step heights, ripple amplitude per wavelength, and a check that the
region's border shows no false wall.

### R9. 48 MP stills, then an ultra-wide macro experiment

**What.**
1. A still mode: AVFoundation photo output at 8064×6048, which our LiDAR format lists, as HEIF
   or Bayer RAW, on a tripod and turntable. Verify first that depth is delivered, the real
   output size (Apple calls `maxPhotoDimensions` "a request, not a guarantee",
   [WWDC26 session 304](https://nonstrict.eu/wwdcindex/wwdc2026/304/)), and capture cadence.
2. Only then, an ultra-wide macro trial at about 2–10 cm. It has no LiDAR pairing and is not
   available to ARKit, so scale comes from R3's measured distance. It needs its own lens
   calibration.

**Why.** For a 3 cm object, the wide camera's 200 mm minimum focus leaves about 200 px across
at 1920 px. Dedicated small-part scanners state minimum objects of 5–10 mm, with working distances from
110–150 mm (Creality Raptor, Otter).

**Caveats.** The format list shows advertised dimensions, not sustained synchronised capture.
The benchmark's objects (60–128 mm) are not "a few cm": print some at scale 0.3–0.5.

**Proof.** A small inspected print (`pin_array`, `relief_tile` and `ball_bar` at reduced
scale): smallest feature recovered, sphere form, and scale on held-out lengths.

### R10. Gaussian or neural surface inside the outline bound

**What.**
- A bounded comparison of PGSR (best documented DTU number among surface splats), 2DGS on
  gsplat (Apache-2.0), or NeuS2 with masks.
- Each starts from our poses, scale and hull, and replaces or fills PatchMatch where it is thin.
- RECONSTRUCTION.md lists "a neural surface with mask and photometric terms started from this
  result" as an idea not yet adopted.

**Products.** KIRI's Featureless Object Scan and 3DGS-to-mesh run in the cloud for exactly the
objects where photogrammetry fails. No accuracy figures are published.

**Caveats.**
- A surface constrained inside a wrong hull cannot restore clipped fins.
- AffineGS changed nothing on the real duck.
- Linux/WSL2 builds and Blackwell CUDA.
- Glossy surfaces stay hard.

**Proof.**
- `groove_fan`, `smooth_blob`, `open_cup`, `fin_comb`: recovered depth and thickness per
  feature, and size error.
- Against R1's lighting arm, which may make it unnecessary.

### R11. Deferred

- **Feed-forward initialisation** (MapAnything with LiDAR depth and intrinsics; Apache
  checkpoint) only for captures COLMAP cannot solve. Judge it on verified poses, not
  registration counts.
- **An Object Capture capture mode in our app.**
  - ObjectCaptureSession gives Apple's guided capture.
  - The app could read each sample through `PhotogrammetrySample(contentsOf:)` (image, depth,
    mask, camera transform and intrinsics, per
    [WWDC24](https://developer.apple.com/videos/play/wwdc2024/10107/)) and send it to the PC.
  - Apple's poses could then serve as a prior or a comparator.
  - Unverified whether the transforms are populated for captured samples on iOS, and what
    still-image cadence it gives.
- **A marker mat on a turntable** that rotates with the object.
  - Scanners rely on markers for global accuracy (Revopoint, Creality Raptor, Artec Point,
    MARVELSCAN).
  - But our A4 ChArUco board never posed precisely enough on a real print, and was removed.
  - Treat it as an assisted workflow, outside the unassisted benchmark, after R1 and R7.
- **An internal gap the review found.** The stereo rule uses depth unvalidated when fewer than
  200 distinct SfM points exist (RECONSTRUCTION.md, "One stereo rule"). Report that case as
  "unvalidated stereo" before adding more reconstruction machinery. This is not a product
  idea.

## 4. What not to copy, and why

- **Splats or NeRFs as the measured output** (Luma, Scaniverse, KIRI 3DGS, Polycam splats).
  - They model appearance.
  - None publishes geometric accuracy for its splat-derived geometry.
  - The room-scale test did not identify which KIRI reconstruction it used, so its 194 mm RMSE
    says nothing specific about splats.
  - A splat may be a texture or a viewer, never the measured surface.
- **LiDAR-mode meshes for objects** (Polycam LiDAR, 3d Scanner App, Magiscan point cloud).
  - Centimetre-level accuracy on objects over 10 cm (Luetzenburg 2021); impractical for small
    parts (Łabędź 2022; Vogt 2021).
  - Our own test: Prompt Depth Anything inherits that noise.
  - LiDAR stays a scale and sanity source.
- **Generative rescue or filling presented as measured** (Magiscan "Auto AI Rescue",
  text-to-3D). Our prior may only remove material, and its surface is marked as its own
  support class. Keep that.
- **Single-frame accuracy as the headline number** (consumer scanner marketing). Kersten 2026
  measured 0.66–1.57 mm std where 0.05–0.1 mm was claimed. Report aligned-model figures with
  maxima (R0).
- **Frame-to-frame tracking without a global check.** Kersten 2026 attributes the Revopoint
  extremes (±7.6 / ±15.3 mm) to unstable fusion, noise, tracking loss and distortion, though
  the high-end systems also reached −15.3 / +9.3 mm extremes on one object. Our consensus and refusal logic
  ("no model" rather than a wrong one) is the right instinct. Do not trade it for frame-to-frame
  tracking.
- **Apple Object Capture as a dependency.**
  - Full detail needs a Mac; iOS gives "reduced" only.
  - It takes no pose or intrinsics input.
  - Its capture data is readable through Apple's API on Apple platforms. Exporting it to the
    PC is possible only through our own iOS app (R11).
  - iOS updates have broken it on new phones
    ([forum](https://developer.apple.com/forums/thread/828928)).
  - Copy its capture UX, not its engine.
- **Cloud processing of personal scans.** Data-use terms change: RealityScan mobile's current
  EULA makes training opt-in; a 2025 report said opt-out. ScanForge stays local.
- **Mandatory markers or boards, sequential matching, dense time-partner stereo.** Products use
  them, but our own measurements rejected these exact variants (RECONSTRUCTION.md, "Measured
  and not adopted", "Removed: four features that did not help", "Board removed"). Product
  analogies do not outweigh local evidence.
- **KIRI's "turntables don't work".** KIRI documents a stationary-subject requirement for
  3DGS. Inference: it follows from modelling the whole image as one static scene. Our label-based route already treats a tripod and turntable as an in-hand capture,
  which works.
- **BundleSDF as the main in-hand route.** Our route gave a poor mesh; it is RGB-D-dependent,
  Linux and Docker only, and non-commercial. The object-pixel SfM route stays.

## Sources not fully read

Figures taken from search summaries rather than the full text:
- the PubMed nasal-cast abstract;
- Vogt 2021 TrueDepth numbers (via [3dmag](https://www.3dmag.com/?p=10437));
- Polycam's accuracy page.

Vendor specifications are claims, not measurements.

