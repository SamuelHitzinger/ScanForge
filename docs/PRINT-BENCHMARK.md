# Printed benchmark objects

Twenty objects to print and scan. The CAD mesh of each is the reference a scan is compared
with, so a scanning method gets a number against something that is not another scan from the
same phone (the duck's only reference so far, see `RECONSTRUCTION.md`).

Each object isolates one thing: a quantity a scan has to get right (scale, flatness, an
angle) or one property that makes scanning hard (a concavity, a thin wall, missing texture,
symmetry). Most carry a ladder from easy to hard, so the result is "down to which size",
not pass or fail.

## Make the files

```powershell
$py = "$env:USERPROFILE\ScanForgeServer\venv\Scripts\python.exe"
& $py -m pip install manifold3d==3.5.4          # once; the rest is already in the venv
& $py server/benchmarks/make_print_models.py "$env:USERPROFILE\ScanForgeServer\data\print_models\v3"
```

Under a minute. The build is deterministic and ends with an error if an object is not one
closed solid, is larger than 135 mm, does not stand on a flat base with its centre of mass
above it, has an edge shorter than a micrometre, or has a part that would start in mid-air
when printed in layers. Output:

| File | Use |
|---|---|
| `stl/NN_name.stl` | millimetres, for the slicer, already in print orientation |
| `reference/NN_name.ply` | the same surface in metres: the `REFERENCE` of `compare_models.py` |
| `manifest.json` | per object: aspect, true dimensions (`datums`), features in the model frame (planes, spheres, holes, regions), print notes, measured volume / area / overhang, STL hash |
| `inspection_sheet.csv` | caliper checks per print, nominal values filled in, a column to write the measured ones |
| `previews/`, `contact_sheet.png` | pictures |

The builders hold the design at scale 1 (largest object 86 mm); the set is printed 1.5 times
that size (`SCALE`, or `--scale`), and every length in the meshes, the manifest and its texts
follows the scale. The numbers below are the printed ones. Earlier builds are kept beside the
current one: `print_models/v1` (scale 1) and `v2` (scale 1.5, thicker bases).

`--only a,b` rebuilds some objects and updates their manifest entries (it refuses a folder
built at another quality or scale), `--quality 3` is a fast draft, `--list` prints the names.
`server/tests/test_print_models.py` checks the set: solids, printability, the stated
dimensions measured on the mesh, the reference in metres.

## The objects

| # | Name | Isolates | Geometry | Read from a scan |
|---|---|---|---|---|
| 01 | `step_gauge` | metric scale, step heights | seven treads, risers 1.5, 3, 6, 9, 12, 15 mm | tread heights plane to plane; length, width, height |
| 02 | `ball_bar` | sphere size, form, spacing | balls of 42, 33, 24 mm on cone stems | fitted radius, residual of the fit, centre distances |
| 03 | `angle_block` | flatness, angles between planes | five sides rising at 90, 75, 60, 45, 30 degrees, flat top | RMS about each fitted plane, angles between planes |
| 04 | `ridge_fan` | sharp convex edges | six roof ridges, apex 120 to 20 degrees | apex height lost to rounding; smallest angle that survives |
| 05 | `groove_fan` | concave edges no silhouette shows | six closed V-grooves, 120 to 20 degrees | recovered depth; share left filled |
| 06 | `hole_ladder` | blind holes: depth against opening | 18 mm deep holes of 4.5 to 21 mm; 15 mm holes 3 to 30 mm deep | floor depth per hole; largest depth / diameter still measured |
| 07 | `wedge_slots` | narrow gaps | two slots widening from 1.5 to 12 mm, 27 and 12 mm deep | width at which the recovered depth halves |
| 08 | `open_cup` | deep interior seen through the opening | cup, wall 3.6 mm above an inner ledge and 8.1 mm below, inner rib, tilted rim | inside surface alone; wall thickness |
| 09 | `fin_comb` | thin walls | seven fins of 1.2 to 6 mm | thickness per fin; thinnest kept as two surfaces |
| 10 | `pin_array` | thin rods and tips | pins of 3 to 12 mm; four cones down to a 1.5 mm tip | diameter and length per pin; where each cone is cut off |
| 11 | `s_shell` | thin shell with two sides | 3.6 mm sheet bent into an S | distance between the two recovered sides along the sheet |
| 12 | `chirp_wall` | how fine a smooth ripple is resolved | ripple, wavelength 30 to 4.5 mm, amplitude 1.5 and 0.75 mm | recovered / true amplitude per wavelength |
| 13 | `relief_tile` | shallow relief with sharp steps | pads and pockets of 0.3 to 3.6 mm; bars of 1.2 to 4.8 mm | smallest step seen; narrowest bars separated |
| 14 | `rock` | control: rough at every scale, nothing hidden | noise-displaced ellipsoid, filled straight down to the base | plain accuracy / completeness: the best case |
| 15 | `smooth_blob` | smooth surface without texture or edges | blended ellipsoids with one smooth dent | accuracy with nothing to match; depth of the dent |
| 16 | `revolve_vase` | full rotational symmetry | solid body of revolution | does it pose at all; radius against height; roundness |
| 17 | `keyed_prism` | six equal faces, one small key | hexagonal prism with one off-centre groove | is the key there, once, in place, 3.75 mm deep |
| 18 | `through_block` | through holes, topology | block 75 x 66 x 60 mm, one chamfered edge, three tunnels that meet inside | genus; tunnel diameters; tunnel walls |
| 19 | `branch_tree` | branches that occlude each other | trunk with six branches ending in balls | position of each ball; branches present |
| 20 | `undercut_cap` | surface that faces down | mushroom, underside rising at 45 to 50 degrees, oval cap off the stem axis | underside and stem separately from the top |

The exact numbers are in `manifest.json` (`datums`, `features`) and in the builder of each
object in `make_print_models.py`.

## Rules the set follows

- Millimetres, +Z up, the object stands on z = 0 the way it is printed. The boxes average
  101 x 68 x 61 mm; the largest extent is 128 mm and the tallest object 115 mm, so a 150 mm bed
  is enough and the phone has to be held at about 30 cm, not the 20 cm of the duck recordings.
- No supports. Overhangs stay at 45 degrees or less, except two small stated ones: the top of
  the 21 mm horizontal hole in `through_block` (a bridge) and the undersides of the 9 mm balls
  of `branch_tree`. No part starts in mid-air: the build slices every object into layers and
  fails on a piece that touches nothing below it.
- Walls and gaps start at 1.2 mm (three lines of a 0.4 mm nozzle), pins at 3 mm, and every
  height in a ladder is a multiple of 0.3 mm, so layers of 0.15 or 0.3 mm reproduce them
  exactly and 0.2 mm layers do not. The ripple of `chirp_wall` and the sheet of `s_shell` are
  drawn in the layer plane, not staircased.
- No object can be turned onto itself, except where that is the test: `revolve_vase` (any
  turn about its axis, which changes no distance to the CAD) and `keyed_prism` (twelve turns
  without the key, one with it).
- No common base plate or marker: it would give every object the same easy features to track
  and hide the differences between them.
- What only carries the features is small, because filament goes into surface: every plate,
  and every floor under a groove, slot, hole or pocket, is 3 mm (`BASE`), and plates end just
  beyond the outermost feature. The features themselves keep their size. The price: a 3 mm
  plate is itself a thin part, so in a hand-held scan (which sees the underside) score the
  features, not the plate.
- Edges are exact (Booleans), and the curved parts of those objects deviate from their formula
  by less than 0.01 mm. `rock` and `smooth_blob` are meshed from a field on a 0.45 mm grid: for
  them the exported mesh is the reference, not the formula (the rock's finest noise is off the
  formula by up to about 0.25 mm).

## Print

One printer, one material, one slicer profile for the whole set; write them down. Matte,
opaque, light filament (grey or white PLA): glossy, dark or translucent material tests the
material, not the method. Print with 0.15 mm layers (they divide the 0.3 mm height grid; 0.1 mm
for `ball_bar` and `rock` if time allows). Per object notes are in `manifest.json` (`print`).
Filament, estimated from the meshes (shell and core volume), not from a slicer: with two
perimeters, 0.9 mm top and bottom skins and 5 % infill the twenty objects take about 750 g of
PLA, the ten of the short list (01, 02, 04, 05, 14 and 09, 10, 13, 16, 20) about 330 g. Most of
that is shell, so the settings that save more are the skins and the infill: 0.6 mm skins (four
0.15 mm layers) take the twenty to about 680 g, and a sparser support for the tops (lightning
infill, counted as 2 %) to about 580 g. More perimeters or infill add nothing to a scan.

**The CAD is the truth only as far as the print matches it.** A consumer FDM printer is off
by 0.1 to 0.2 mm, rounds every sharp edge to about a nozzle radius and can bow thin fins. Before
scanning, measure each print with calipers against `inspection_sheet.csv` and keep the sheet.
A difference between two methods that is smaller than the print's own error means nothing;
a print that is off by more than 0.3 mm on a checked dimension should be reprinted or its
measured values used instead of the nominal ones.

## Scan

- Two looks of the same print: first plain, then speckled with a fine marker (irregular dark
  dots of about 1 mm, 2 to 4 mm apart; ink, not thick paint). Plain shows what a method does
  without texture, speckled shows its geometry once texture is no longer the limit. Without
  the second look most objects would only repeat the result of `smooth_blob`.
- Standing on the table and turned in the hand are two tracks. `undercut_cap`, `open_cup` and
  the underside of every object differ between them.
- Three recordings per object and look. Compare methods on the same recordings.

### Scan protocol (2026-11-18)

For the five composite prints this protocol is replaced by "Composite benchmark loop (2026-12-01)" below.

The capture app of 2026-11-18 (CAPTURE-INPUT-QUALITY.md, "2026-11-18") is frozen for the series: same build,
same settings, for every print. Its device checks (CAPTURE-INPUT-QUALITY.md, "Device test protocol";
`server/scripts/check_capture.py`) must pass first. 4032 recordings are processed with the 1920 budgets by
default; full size (`--set full_resolution=true`) needed 49.8 GB RAM for 100 synthetic views (RECONSTRUCTION.md,
"Full-resolution recordings"), so try it on one real scan while watching memory before using it for the series.

1. **Before scanning, measure each print** with calipers and fill `measured_mm` in `inspection_sheet.csv` (a
   copy per print, named after it). Measure each value three times and write the median. For `ball_bar` also note
   the outside distance between each pair of balls (centre spacing = that minus the two radii) in a comment
   column; the scorer maps overall sizes, risers, ball diameters, hole and counterbore diameters, pad heights and
   the key depth (`score_print.py --measured`). Write down printer, filament, layer height and slicer profile.
2. **Light and place:** the same diffuse light for every recording; the print on the same matte sheet; phone at
   about 30 cm (the "too close" warning starts at 21 cm).
3. **Settings on the intro screen:** Workflow "Stationary object" for the standing track, "In hand" for the hand
   track; Exposure "Legacy" (the default; do not change it during the series); Resolution 1920 × 1440 or 4032 ×
   3024 (the A/B arm; see 5); Live guidance as you had it (do not change during the series).
4. **Pass 1:** tap the object, wait for the countdown, record a full turn (walk round it standing; turn it in the
   hand). If "Too fast" shows, slow down until it goes; if "Too close", step back.
5. **A/B:** record each print at both resolutions in the same sitting, in a random order written down beforehand
   (for example a coin flip per print), same light, same distance and the same motion.
6. **Flip pass (standing track):** on the "Saved" screen tap **Flip pass**, turn the print upside down in the same place and record it again. It keeps the workflow and
   resolution of pass 1. Use **Retake** only to replace a failed pass.
7. **Send** every pass (each is its own job; the project screen lists all passes). Keep the recordings on
   the phone until the PC has them.
8. Three recordings per object, look and arm; plain look first, speckled second.

## Score

```powershell
& $py server/scripts/recon/compare_models.py <scan.glb> "$env:USERPROFILE\ScanForgeServer\data\print_models\v3\reference\14_rock.ply"
```

Read the rigid result first (it keeps the scan's own scale, so a scale error shows), then the
one with free scale (shape alone) and the size ratio. Whole-object numbers hide small
features under a large correct base: for the ladders, measure the features listed in
`manifest.json` one by one, and count a feature that is absent as absent, not as error zero.
A suite entry needs `"reference": ".../reference/NN_name.ply"` (see "Ground truth and how to
test a change" in `RECONSTRUCTION.md`).

Check the registration before trusting a number. On simulated scans (the reference made 2 %
larger, 0.15 mm of noise, a random pose) `compare_models.py` placed 19 of the 20 objects
correctly: size ratio +1.8 to +2.1 %, median distance 0.07 to 0.08 mm with free scale.
`keyed_prism` is the exception by design: a fit of the whole surface lands on any of its
twelve turns, so try all twelve (`datums.turns_of_the_body_without_key`) and keep the one that
fits the key. A scan of `revolve_vase` can sit at any turn about its axis; that is correct.

Per-feature measurement: `score_print.py`, see "Per-feature score (2026-11-18)" below.

## Per-feature score (2026-11-18)

**Measured** = numbers produced by running the scorer on simulated scans; **inferred** = expectations not yet
checked against a real scan. Composite support: `mechanical` is covered (planes, stair, holes, counterbore,
grooves, ribs); most features of `control`, `benchy`, `thin_parts` and `near_symmetric` are reported as
`not_supported` (cavities, flutes, fins, pins, lattice, helix) and only their planes and overall sizes are scored.

```powershell
& $py server/scripts/recon/score_print.py <scan.glb> --manifest "$env:USERPROFILE\ScanForgeServer\data\print_models\v3\manifest.json" --object 02_ball_bar [--measured inspection_sheet.csv] [--out result.json]
```

Library: `server/scanforge_server/handheld/recon/feature_score.py`; tests: `server/tests/test_feature_score.py`.
The scan may be in metres or millimetres and in any pose. The output is JSON schema
`scanforge-print-score-v1` plus a short table.

### What it measures

Each feature in `manifest.json` is fitted locally from the scan points near it, with the CAD value beside it, in
the style of VDI/VDE 2634 Part 2:

| Kind (manifest) | Measured on the scan |
|---|---|
| `sphere` | Least-squares sphere on the points within 2 mm of the nominal ball, above `usable_above_z_mm` (no stem). Reports: diameter error (size); form = range of the radial residuals (probing error PF); RMS and p90 of the residuals; centre. |
| sphere pairs | Distance between fitted centres against `centre_distance_*` (VDI SD). This is a length, and a probing size error does not change it. |
| `plane` | Least-squares plane on the inner part of the face: at least 1.5 mm from every edge, from the exact CAD triangles. Faces without extents in the manifest work too. Reports: flatness (range, RMS, p90), offset along the normal, normal error, and the angles in `dihedral_deg` / `incline_deg`. |
| `tread_*` planes | Step heights plane to plane, along one normal fitted to both treads (`riser_mm` chains, e.g. mechanical `top` -> `tread_0`). |
| `edge` (V-groove, concave) | Rays cast on the scan mesh down the groove's opening direction, across the apex line, every 0.5 mm. The deepest hit per station is taken, then the median over stations. The reference is a plane fitted to the surrounding surface 1.5 to 3.5 mm beside the opening. Its scan points must face the opening within 20 degrees, and its CAD ring keeps 0.5 mm from the face's edges, so a chamfer or fillet beside it is not taken for it. Reports: depth, and recovered / nominal. |
| `hole`, `counterbore` | Floor depth by rays on the axis disc (or the bore annulus) against the plane round the opening. Wall diameter by a circle fit on the wall, 1.5 mm from the floor and the rim. |
| `region` with `step_mm`, `depth_mm` / `height_mm` | Pads, pockets, engraved grooves, embossed ribs and the prism key. The opening side is found from the CAD. Median floor / top level against the surrounding plane. |
| `region` with `bar_width_mm` | Modulation = median height at the bar centres minus at the gap centres, over the bar height. |
| `chirp` | Per wavelength window: a sinusoid of the known phase law (with taper window) fitted to the ripple profile from rays. Reports: recovered / true amplitude. |
| unlisted planar CAD faces | Scored too, as `implicit_*` planes: ends, sides, base, the groove_fan top. They give the overall sizes. |

Statuses:
- `scored`;
- `absent`: fewer than 25 scan points, under 10 % of the feature's CAD surface covered, or under half the probe
  stations hit. An absent feature is never an error of zero, and it never counts as recovered in a ladder;
- `ill_conditioned`: a sphere fitted from a cap under 90 degrees, or a plane whose points span under 30 % of its
  face along either axis. No number is reported;
- `deviates`: a plane or sphere where scan points lie on the usable face but 2 to 10 mm off it, more than 2 mm
  from any CAD surface, and seen from outside along the face normal (closed bubbles inside a scan do not count). This is a bulge, dent or blob that the 2 mm selection band would otherwise hide. The
  feature gets this status when more than 2 % of the face's points are out, or when one connected patch of them
  exceeds 0.5 mm2. The fit's numbers are kept in `beyond_band` (share, area, largest patch, max deviation), but
  the feature is left out of the summaries, and steps and lengths built on it are not scored;
- `no_reference`: a depth or height (groove, hole, counterbore, pad, pocket, engraved, embossed, key) needs a
  plane fitted to the scanned surface round the opening. With fewer than 12 scan points there, no number is
  given, and the feature never counts as recovered. There is deliberately no fallback to the CAD level: that
  would be a depth against the registration;
- `not_supported`: with the reason. These are countersink, teardrop hole, fillet radius, text, regions without a
  depth (through slot, hidden chamber, ridge slot), convex edges with no surface beside them facing the same way
  (mechanical ridge apex, bevel, nosings), revolution / flutes / cavity / ring / cylinder / cone / lattice /
  helix ...

Ladders: the hardest member whose recovered size is at least 50 % of nominal (`smallest_recovered`) and at
least 90 % (`smallest_recovered_strict`). For example: groove apex angle, pad height, pocket depth, bar width,
ripple wavelength, step height, hole depth / diameter, engraved depth, rib height. A ladder whose recovery is
not monotone is flagged.

Summaries per group (as measured and after scale removal) give:
- mean = the signed bias;
- std;
- p90 and max of |error|.

The groups are sphere size, form and spacing; flatness; angles; steps; depths; recovery loss; hole diameter;
ripple. There is also the whole-surface deviation from scan to CAD (signed and absolute, grip left out) and the
share of the CAD covered within 1 mm.

### Registration that cannot absorb the errors it measures

1. Coarse:
   - identity when the scan already overlaps the manifest frame;
   - otherwise the coarse alignment of `compare_models.py` (FPFH + RANSAC from several seeds, then its
     symmetric rigid fit).
2. Fine: rigid only, never a scale. It is a point-to-plane ICP on the datum surfaces: the planes and the body,
   without the grip box, the spheres, the grooves, holes, regions and ripple faces. A scan point is used only if
   its nearest CAD point is a datum point.

   The trim is about the median **signed** residual: 3 MAD, never tighter than the 90 % quantile or 0.1 mm.
   Trimming the largest |residual| instead walked a uniformly fat scan sideways by 0.29 mm, because it dropped
   one of two opposite faces (measured, simulated step_gauge).

   Planes are datum surfaces on purpose. What is scored on them (flatness, angles between fitted planes,
   plane-to-plane distances) does not depend on the rigid pose.

   A plane's **offset** along its normal does depend on the pose. Suppose every datum point is offset by d. The
   fit answers with the translation t = -d M⁻¹ m, where M is the mean of n nᵀ and m the mean of n over the datum
   points it used (rotation left out). A plane with normal n then reads d·q, with q = 1 - nᵀ M⁻¹ m, reported as
   `offset_sensitivity`. A closed datum set has m = 0 and q = 1.

   If q < 0.5, the fit has slid the scan along that normal and absorbed the offset. Then
   `offset_observable: false` is set: the number is kept, it is left out of `plane_offset_error_mm`, and a warning
   is given (the CLI marks it `*`). Under a 1 % scale, the trimmed fit drops the far end faces, so those faces are
   flagged too, and rightly.

   Measured: a step_gauge scan 0.3 mm fat, with its underside missing, is registered 0.30 mm low. Its treads read
   -0.003 with q 0.016 and are flagged. The risers and sides read +0.304 and +0.300 with q about 1.0, and they are
   observable.
3. Symmetric objects (`keyed_prism`, `near_symmetric`): the turns listed in
   `datums.turns_of_the_body_without_key` are tried. The scorer keeps the turn whose key surface lies on the scan
   and reports it (measured: a prism turned by 120 degrees comes back as turn `z 240 deg`, key depth 3.75).
   Before the datum fit, the coarse pose and its half turns about the CAD box axes are compared on ALL surfaces
   (spread of residuals about the median signed residual). The datums alone can be symmetric where the features
   are not: without its rippled faces, chirp_wall is a box, and a half turn swapped the 1.5 and 0.75 mm ripples
   (measured, then fixed).

### Scale, separately from shape

Lengths are of two kinds:
- **Unidirectional** (sphere-centre spacings; distances between parallel planes that face the same way, such
  as tread to tread or riser to riser) carry the scale alone: measured = s L.
- **Bidirectional** (opposite faces with material between them, sphere diameters) also carry the surface offset
  d: measured = s L + 2 d (or - 2 d across a gap).

How s and d are found:
- s comes from the unidirectional lengths of at least 10 mm, and d from the bidirectional ones given s.
- The unidirectional lengths are grouped by the axis they measure: the plane normal, or the line between sphere
  centres, within 15 degrees. Each group gets its own least-squares ratio and standard error, with an uncertainty
  floor of 0.01 mm per length. Outliers are rejected inside a group (3 MAD), never a whole direction.
- If two directions differ by more than max(0.2 %, 3 combined SE), the scale is **anisotropic**. Then:
  - `scale.anisotropy` lists the disagreeing pairs;
  - `per_direction` gives each group's ratio;
  - `per_axis` gives a diagonal model fitted to all lengths in the manifest axes (ratio - 1 = sum of d_a² e_a).
    An axis no length measures takes the mean of the measured ones and is flagged `measured: false`;
  - a warning is given.

  The scale removal then divides each axis by its own factor. The headline ratio is the mean of the measured axes:
  one number does not describe such a scan.

  Measured: step_gauge stretched 1 % along z only gives z +1.000 % (SE 0.009), x 0.000 % (SE 0.014), headline
  +0.5 %, offset 0.000, and no length rejected. Step 6 reads +0.15 as measured and 0.000 after removal. Before
  this fix, all six x lengths were rejected as outliers, and the scan read as an isotropic +1.000 % with a
  fictitious offset of -0.08 mm.
- Without a unidirectional length, s and d are fitted jointly when there are bidirectional lengths of different
  sizes (groove_fan: 120 / 60 / 18 mm).
- With a single size (angle_block: top to base only), the scale is "not determinable". A 0.3 mm offset would
  otherwise read as a +1.8 % scale (measured).
- Planes carry a length only if their usable face is at least 2.5 mm wide both ways.

The free scale of a global similarity fit is reported for comparison only: it takes a fat scan for a larger one.

Every shape metric is reported twice: as measured, and after the scan is scaled by 1 / s about its centroid and
re-fitted rigidly.

### Caliper values (`--measured`)

Inspection sheet rows map to features by their text:

| Sheet row | Scan quantity |
|---|---|
| `overall size along x/y/z` | The two outermost opposite planes, when they bound the CAD box. Not measurable where a curved surface sets the box (ball_bar; chirp_wall along y). |
| `riser k height` | Step k |
| `ball a/b/c diameter` | Sphere |
| `hole diameter D` | Hole wall diameter |
| `pad height H` | `pad_+H` |
| `counterbore diameter` | Bore wall diameter |
| `key depth` | Key region |

Other rows are listed as `unmapped`. Examples: the groove widths at the top, the bar widths, `tile thickness`,
`plate thickness`, and hole_ladder's `row 1 hole diameter D` / `row 2 hole depth D`.

A row whose rule matches several features is listed under `inspection.ambiguous` with the candidates, and is not
used. The exception is when the explicit table `SHEET_EXPLICIT` (object, dimension -> feature id) resolves it.
Every row of both sheets was checked. The only ambiguity is composite_v2 `02_mechanical` "hole diameter 6",
which could be either 6 mm hole; it is resolved to `hole_6x12`, the depth-ladder hole.

Each mapped row reports scan - CAD, scan - print and print - CAD. The measured values become the references of
the lengths behind the scale. For example, a tread-to-tread length takes the sum of the measured risers.

A length the sheet does not measure takes the CAD nominal times the print's own size ratio along its direction,
from the sheet's overall sizes. Otherwise lengths with and without a caliper value would disagree on a print that
is off scale, and fake an anisotropy.

Measured on a simulation: a print 1 % too large, with calipers reading 1 % too large, gives a scale of
0.00 ± 0.05 % against the print. A riser reads +0.15 mm against the CAD and 0.00 against the print.

### Proof on simulated scans (measured, 2026-11-18)

How the simulated scans are made: the CAD reference is subdivided, then known errors are injected:
- a uniform scale about the centroid;
- a 0.3 mm offset along the vertex normals (a miter at sharp vertices, so flat faces move exactly 0.3);
- edges rounded with radius r: opening then closing of the solid on a 0.25 mm voxel grid of exact distances,
  then marching cubes. The groove floors land within +0.02 to +0.06 mm of the analytic r (1 / sin(a/2) - 1);
- a feature's triangles deleted;
- a random pose, 0.1 mm normal noise and 25 holes of 2 to 4 mm.

Script: `data/experiments/preprint-20261118/scorer/scratch/run_simulated.py`; full table: `scratch/simulated_table.md`.

The objects are step_gauge, ball_bar, angle_block, groove_fan, chirp_wall and relief_tile from v3, and mechanical
from composite_v2. The scorer ran with default parameters. Numbers are in mm unless marked.

| Injected | Recovered |
|---|---|
| Nothing (clean CAD) | Scale 0.000 %. Flatness, steps, spacings and angles 0.000. Sphere diameter -0.008 and groove_20 depth -0.033: the CAD's own floor (tessellation chords, ray spacing), reported per feature as `cad_self`. Ripple amplitude within 0.001. |
| Scale +1 % | Scale +1.000 % on the six objects that have lengths. angle_block reports "not determinable". As measured, the spacings are +0.72 and step 6 is +0.15. After scale removal, every shape metric is back to the clean value: sphere diameter -0.008, steps 0.000, depths as clean. |
| Offset +0.3 (scan fat) | Offset +0.296 to +0.300; scale 0.000 %. Sphere diameters +0.592 (that is +0.6 minus the 0.008 floor); spacings 0.000; steps 0.000; flatness 0.000. Groove depths change by the geometric amount 0.3 (1 / sin(a/2) - 1), up to 1.43 on the 20 degree groove. The global similarity fit reads this offset as a scale of +0.6 to +1.25 %. |
| Scale +1 % and offset +0.3 | Scale +1.000 %; offset +0.299 to +0.303. After scale removal the sphere diameters are +0.592, the offset alone. |
| Edges rounded, r = 0.75 | Groove depths 0.02 to 0.04 below the analytic closing. groove_20 keeps 76 % of its depth. The 90 % ladder moves from 20 to 45 degrees (the 50 % ladder does not move: every groove keeps >= 76 %). Bars: 1.2 mm modulation 0.19, 1.8 mm 0.89; the ladder moves from 1.2 to 1.8 (50 %) and 2.4 (90 %). Ripple at 5 mm wavelength: 0.92. Flat faces away from the edges stay at 0.000 (groove_fan top, relief top, treads). Faces narrower than about 3 mm show 0.13 to 0.27 form: step_gauge risers, ball_bar plate sides. |
| A ball, a hole or a pocket deleted | Status `absent`, and so are the spacings that need it. The other features are unchanged. |
| (all 46 cases above, after the review fixes) | No false `deviates`, `no_reference` or `ill_conditioned`, and no false anisotropy. The numbers in this table are unchanged by the fixes; the clean mechanical holes went from -0.005 to 0.000 (cleaner reference ring). |
| Random pose, noise 0.1, 25 holes | Every object registered: coarse alignment, then a half-turn check, then the datum fit. chirp_wall is no longer flipped. Scale error +0.002 to +0.060 %. Sphere diameter -0.007; sphere form 0.69; flatness 0.5 to 0.65 (the noise range); steps within 0.025; angles within 0.5 degrees; 0.3 mm pads ±0.05. |

The proof is the 19 tests in `server/tests/test_feature_score.py` (about 58 s on an idle PC):
- clean scans read zero;
- 1 % scale reads 1.00 ± 0.05 % and is removed from the shape metrics;
- a 0.3 mm offset gives +0.6 on the diameters and nothing on spacings, steps, flatness and scale;
- rounded V-grooves lose the analytic depth to within 0.1, and the strict ladder moves;
- rounded relief bars move the bar ladder;
- a deleted ball or hole is absent;
- a pose with noise and holes still scores;
- the keyed prism finds its turn;
- caliper values become the references;
- partial fits are `ill_conditioned`;
- the CLI runs;
- review cases (2026-11-18, cross-provider review):
  - a z-only stretch reports per-direction scales and an anisotropy;
  - a 3 mm bulge makes the face `deviates`, and it is kept out of the flatness summary;
  - with mechanical's top missing, every hole is `no_reference` and the hole ladder is empty;
  - "hole diameter 6" is `ambiguous` without the explicit table, and `hole_6x12` with it;
  - with the underside missing, the tread offsets are `offset_observable: false` and left out of the summary.

### Review cases (measured, 2026-11-18)

| Case | Before the fix | After |
|---|---|---|
| step_gauge z stretched 1 % only | Scale +1.0000 % (SE 4e-16 %), offset -0.0825, x lengths rejected, steps 0.000 after removal | z +1.000 %, x 0.000 %, `anisotropy` 1.0 %, headline +0.5 %, offset 0.000; step 6 +0.15 as measured, 0.000 after per-axis removal |
| 3 mm bump on the -y side | Flatness 0.000, scored | `deviates`: 40 points (0.8 %), patch 13.3 mm2, max +2.98 mm; left out of the summaries |
| mechanical top deleted | hole_6x12 depth 11.9999 from the CAD level, counted in the ladder | All five holes and the counterbore `no_reference`; hole ladder empty. Before the ring fix, hole_9x4.5 still read 4.43 / 5.32 from fillet and bevel points beside the ring |
| "hole diameter 6" row | Silently hole_6x21_cross | `ambiguous` (hole_6x12, hole_6x21_cross) without the table; hole_6x12 "explicit table" with it |
| Offset +0.3, underside deleted | Treads +0.002 as if exact | Treads -0.003, q 0.016, `offset_observable: false`; risers +0.304 (q 1.0) observable; summary offset +0.304 |

### Not yet known (inferred)

- **No real scan has been scored yet.** On real scans the datum fit sees the same errors as the features: a
  locally swollen or drifting surface, and missing undersides. With the base absent, the rigid fit can move along
  the vertical axis. Plane-to-plane distances and fitted angles do not care; plane offsets and sphere centres do.
- The selection band is 2 mm about the nominal surface. A scan more than about 2 mm off before the fit loses
  features: they report as absent, or as `deviates` if the surface is still on the footprint. A scale error over
  about 2 % on a 100 mm object, or a bad pose, does this. Check `registration.residual` first.
- Anisotropy is only tested along directions that have unidirectional lengths:
  - angle_block has none;
  - groove_fan and relief_tile have only bidirectional sizes (joint scale and offset, isotropic by assumption);
  - step_gauge has z and x, but not y.
- Observability covers plane offsets only. Sphere centres and hole axes have the same weakness when the datums
  are one-sided, and that is not flagged yet.
- Noise in the simulation is correlated over the vertex spacing, about 1 to 2 mm. With 0.1 mm of noise:
  - scale from treads ±0.07 %;
  - sphere form range 0.3 to 0.6 mm, against 0.01 mm clean.

  Phone scans are expected to be correlated over larger patches. Then the scale and flatness are noisier than in
  this table.
- Features under the phone's resolution (see "Below what a phone resolves") will show as low recovery or as
  absent, not as errors. Examples: relief pads under 0.6 mm, mechanical 0.6 mm groove and rib, the ripple under
  about 6 mm wavelength. This is expected and not yet measured.
- Rays need a mesh with consistent outward faces. Inward faces are flipped automatically. Mixed orientation
  switches off the facing check, with a warning.

## Composite set (development loop)

Five objects for the loop: print, scan, compare with the CAD, improve the pipeline, repeat.
Each one is hand-sized (largest extent 60 to 95 mm) and stands on the table. Each combines many
of the features above instead of isolating one. Builder: `server/benchmarks/make_composite_models.py`.
It imports `make_print_models.py` and reuses its Booleans, meshing, weld, printability checks,
pictures and inspection sheet; the twenty objects above are unchanged and still byte-identical.
Tests: `server/tests/test_print_composite.py`.

```powershell
& $py server/benchmarks/make_composite_models.py "$env:USERPROFILE\ScanForgeServer\data\print_models\composite_v2"
```

Version 2 (`print-benchmark-composite-v2`, folder `composite_v2`) replaces version 1
(`composite_v1`, kept unchanged on disk). The duck-like creature is gone; object 03 is now the
official 3DBenchy, and the other four are more complex.

The builders hold the printed size directly (no `--scale`); `--only`, `--quality` and `--list`
work as above. `--benchy PATH` points at the local copy of the official 3DBenchy STL; the default
is `data/print_models/sources/3dbenchy_official/3DBenchy.stl`.

The build fails if an object:
- is outside 60 to 95 mm;
- has the wrong genus;
- lacks a grip region;
- has more than 2 mm2 of facets past 47 degrees;
- or if the five plain prints need more than 150 g.

These come on top of the checks of the twenty. Only the Benchy may waive checks (see the
exceptions below).

| # | Name | Size mm | g | Features |
|---|---|---|---|---|
| 01 | `control` | 80 x 62 x 59 | 28 | rock: half ellipsoid with six noise octaves (40 to 1.8 mm, 2.8 to 0.06 mm); a curved crack across the top, down to z 30 (1.6 mm wide at its floor, widening upwards, about 25 mm deep at the summit); a V slot 9 mm deep down one side (1.4 to 4.1 mm wide); a cave 10 mm below the convex hull whose roof slopes at 51 degrees; a crater 8 mm below the hull on the top, where no outline shows it; plain grip band below 9 mm |
| 02 | `mechanical` | 94 x 51 x 33 | 30 | planes; 45 degree chamfer, 30 degree bevel, 60 degree ridge flanks, 70 degree ridge end; vertical fillets r 8, 3, 1.5 and an edge fillet r 4 beside sharp edges; stair with risers 0.6, 1.2, 2.4, 4.8, 9.6 mm; blind holes 9/4.5, 7.5/7.5, 6/12, 4.5/13.5 mm; counterbore 10 x 3 mm on a 5 mm through hole; 90 degree countersink 11 to 5 mm, 15 mm deep; 3 x 13 mm through slot; 6 mm hole 21 mm deep met by a 5 mm teardrop cross hole from the back face; a 10 mm chamber seen only through a 2 mm slit; "SF" engraved 0.9 mm (1.4 mm strokes); grooves 0.6, 0.9, 1.2 mm deep in the front face and ribs 0.6, 0.9, 1.2 mm high on the back (2 mm wide); 4.6 mm ridge slot; genus 3 |
| 03 | `benchy` | 60 x 31 x 48 | 11 | the official 3DBenchy, unmodified: 40 degree bow overhang, roof and window bridges, cargo box (inside 8 x 7 x 9 mm), 10.5 x 9.5 mm front window, 9 mm round rear window with 12 mm flange, two arched doors, roof 23 mm long tilted 5.5 degrees, chimney (7 mm top) with a 3 mm hole 11 mm deep, two 4 mm hawsepipes, slanted rod holder, 0.1 mm name plate; genus 5 |
| 04 | `thin_parts` | 93 x 44 x 27 | 21 | fins 1.2 to 3 mm; pins 3, 4, 5 mm; cones from 6 and 7.5 mm to a 1.5 mm tip; 1.8 mm C wall; a 2 mm lattice wall with 10 diamond (45 degree) through holes (3.4 mm sides, 1.56 mm bars); a pointed arch (8 mm opening, 2 mm band); a wall tapering from 3 to 1.2 mm; a 1.6 mm shelf leaning at 45 degrees; a post with a two-turn helical rib (pitch 8 mm, 45 degree underside); a loop with a 9 mm teardrop hole; genus 12 |
| 05 | `near_symmetric` | 57 x 57 x 81 | 26 | goblet-like vase with twelve flutes 2 mm deep on the belly (z 17 to 56), so every side looks alike. It is an open cup: 3 mm walls from a floor at 54 mm, 21 mm opening, 46.8 mm wide inside. One key, 3.6 mm wide and 1.8 mm deep, at azimuth 0 from 64.2 mm through the lip |

The five plain prints need about 116 g together, below the 150 g budget. That is with two walls
and 5 % infill, by the same rule of thumb as above: 0.9 mm shell plus 5 % of the rest, PLA. The
rule is geometric, not slicer output; it gives 771 g for the twenty, against the 750 g stated.

Objects 01 to 04 cannot be turned onto themselves (tested: every turn in 30 degree steps, and
the half turns, leaves at least 5 % of the volume outside). `near_symmetric` fits itself at
every 30 degree turn about z, except at the key; turns between those miss the flutes. Register
the body, try the twelve turns, and keep the one that fits the key, as with `keyed_prism`.

**3DBenchy.** The file is the official single-part STL from the Creative Tools repository
linked from 3dbenchy.com:
- URL: https://github.com/CreativeTools/3DBenchy, `Single-part/3DBenchy.stl`;
- commit `b542785` (2016-10-21);
- 11 285 384 bytes;
- SHA-256 `6ab57f1c3f8e86bc3cbd302c6fa6270acf06277c6335454e922419c25d42e97e`.

It lives in its own folder `data/print_models/sources/3dbenchy_official/`. That folder also holds
the official multi-part files, used only to locate features. The builder reads the file as bytes,
refuses any other hash, and parses it as a binary STL with numpy only.
`stl/03_benchy.stl` is the official file, byte for byte.

The reference is the same mesh with one true defect removed. 552 of the 225 706 triangles have
two bit-identical corners: they have zero area, and with them in, 493 edges belong to four to
eight triangles. The builder merges bit-identical vertices and drops those 552 triangles. The
result is a closed 2-manifold of genus 5, and its volume, 15.551 cm3, matches the published
15.55 cm3. No vertex moves (tested: the vertex set equals the file's corners).

The features in the manifest come from the published dimensions (3dbenchy.com/dimensions and
/features), placed by the official multi-part files and by ray casts on the mesh:
- box top 15.5 mm; cargo box inside 8 x 7 mm, 9 mm deep;
- chimney hole 3 mm, 11 mm deep; chimney top 7 mm;
- front window 10.5 x 9.5 mm; rear window 9 / 12 mm with a 0.3 mm flange;
- hawsepipes 4 mm with a 0.3 mm flange;
- doors;
- roof 23 mm long, tilted 5.5 degrees;
- bow overhang 40 degrees to the bed;
- rod holder;
- name plate 0.1 mm proud.

**Licence.** 3DBenchy was long distributed under a no-derivatives licence. 3dbenchy.com now
publishes it under CC0 1.0 (public domain, checked 2026-11-17); its licence page still
asks for credit (#3DBenchy, 3DBenchy.com) and for the original STL to be used unchanged for
comparisons. This set keeps the plain STL byte-identical and is for private, non-commercial
test use. Do not redistribute the composite files; whoever needs them gets the Benchy from
3dbenchy.com.

**Grip zone.** Each object has a part to hold it by in hand-held scans:
- `control`: the plain lowest 9 mm of the rock;
- `mechanical`: the tang;
- `benchy`: the lower hull sides below 6 mm, between the cargo box and the bow;
- `thin_parts`: the tab;
- `near_symmetric`: the stem and foot.

It is a `region` named `grip` in `features`, with `exclude_from_scoring: true`: leave every
surface point in that box out of the scores, because fingers cover it. No scored feature lies in
it (tested).

**Speckle (optional second colour).** For a multi-colour printer each object also has irregular
dots inlaid flush into the surface:
- 1.6 to 2.6 mm across (equivalent diameter; at most 3.3 mm long);
- outlines at least 2 mm apart;
- 0.6 mm deep below the tangent plane at the dot centre;
- a fixed seed (20261117 + id).

Dots are kept off:
- edges, grooves, and anything thinner than 2.4 mm;
- surfaces facing more than 20 degrees below horizontal;
- any place where the body round a pocket would start in mid-air (such dots are dropped and the
  cut is redone);
- on the Benchy, boxes 1 mm round every fine detail: chimney, cargo box, windows, doors,
  hawsepipes, rod holder, name plate, and the underside with its lettering.

They cover 5 to 6 % of the surface of the rock, `mechanical` and the vase, 3 % of `thin_parts`
(plate and tab), and 1 % of the Benchy (33 dots on deck, roof and upper hull).

| File | Use |
|---|---|
| `stl/NN_name.stl` | the plain body: the default print; its surface is the reference (for 03, the official file) |
| `stl/NN_name_speckle_body.stl` + `stl/NN_name_speckle_dots.stl` | colour 1 and colour 2, same coordinates; together exactly the plain body |
| `reference/NN_name.ply` | the plain surface in metres, for `compare_models.py` |
| `reference/NN_name_speckle.ply` | the same surface in metres with the dot outlines imprinted and per-vertex colours (dot or not), for a synthetic renderer; vertices are not shared across a dot outline, so use the plain PLY for geometry |
| `previews/NN_name_speckle.png` | the speckled look; `contact_sheet.png` shows plain and speckled side by side |

The speckle replaces the marker speckle of the twenty only on a multi-colour printer. Mind the
purge: on a single-nozzle printer that swaps filament (AMS, MMU), almost every layer holds dots,
so every layer costs two swaps. The purged filament can then be several times the object's own.
A tool changer, or purging into infill, avoids most of that. Print the plain body first in any
case: the plain look is the harder test, `near_symmetric` above all (the speckle breaks its
symmetry).

`manifest.json` holds, per object:
- `datums`;
- `features`, each scorable feature with its geometry: planes with extents, holes with depth,
  counterbore, countersink, cross hole, pocket, text, grooves, ribs, fillets, edges, the crack,
  slot, cave and crater with their depth below the convex hull, the lattice hole centres, the
  helix, the arch, the tapering wall, the shelf, flutes, cup and key, and the Benchy's published
  features;
- the grip region;
- the filament estimate;
- `rule_exceptions`;
- the speckle (seed, rules, keep-out boxes, dot centres, sizes and gaps).

For the Benchy, `datums.source` and `datums.repair` record the origin and the repair.

**Exceptions to the rules above.**
- `thin_parts`: the cone tips end at 1.5 mm, as in `pin_array` (where a cone is cut off is the
  measurement). The tapering wall ends at exactly 1.2 mm.
- `control`: the overhang fill under the cave roof and the noise rises at about 51 degrees, and
  marching cubes leave under 1 mm2 of facets just past 47 degrees.
- `mechanical`: the hidden chamber's shoulders and the teardrop cross hole rise at exactly 45
  degrees.
- `benchy`: waives the rules by design, because it is a torture test that prints without
  supports:
  - overhangs past 45 degrees (bow, roof underside, window and door tops; 529 mm2);
  - 0.3 mm flanges and a 0.1 mm name plate under the 1.2 mm rule;
  - heights off the 0.3 mm grid;
  - three islands of the stern sign up to 0.13 mm from material (they print on the perimeter
    below);
  - edges down to 0.999 um from its 0.001 mm tessellation (no reader merges them in the metre
    reference).

**Below what a phone resolves at about 25 cm.** A phone camera at 25 cm sees about 0.1 to
0.15 mm per pixel. Depth from multi-view stereo on plain PLA is good to roughly 0.3 to 0.5 mm.
So these are expected to be missing or merged; record whether they show:
- the Benchy's 0.1 mm name plate and its lettering under 2 mm;
- its 0.3 mm flanges;
- the 0.6 mm groove and rib of `mechanical` (0.9 mm is marginal);
- the rock's finest noise octaves (1.8 and 2.6 mm wavelength, 0.06 and 0.12 mm amplitude);
- the floor of the 1.6 mm crack;
- the inside of the hidden chamber and of the 2 mm slit;
- the 1.2 mm fin;
- the helix underside.

## Composite benchmark loop (2026-12-01)

The five composite prints exist (`print_record.json`: green PETG Basic on an X1 Carbon, 0.16 mm layers, tree
supports removed by hand). Ground truth: `reference/NN_name.ply` and `manifest.json` in `composite_v2`. The
`ScanForge Ref.3mf` the user sliced holds the same five meshes (checked 2026-11-30: extents and volumes equal).
Loop: record each print once, freeze the recordings, then run every pipeline change on all of them and score it
against the CAD. Protocol and harness were planned with GPT-6.2 Astra (2026-12-01).

### Session protocol

One round = five prints x (Stationary + its Flip pass, In hand) = 15 recordings. Finish round 1 before any
repeat. Round 2 is a later independent repeat: different placement and the objects in reverse order (05 to 01).
Its job is to check that a change helps on a second take too. Not yet: speckle, the resolution A/B, joined flip
models (FINDING-flip-second-poses.md: a synthetic flip pass was accepted with wrong poses).

Keep these the same for every recording:
- one app build;
- Mode **Object**;
- **Advanced** untouched: Object name **empty** (the server uses it as a detection prompt, not as a label),
  Resolution and Exposure **Automatic**;
- the same room and light: bright and diffuse, no lamp or sun shining straight on the glossy PETG;
- a matte, plain, non-green sheet under the print, with fixed objects around it (books, a box). The background
  gives the stationary track something to lock on to.

In the app, **+** starts a new scan. Each step below is a new scan, except Flip pass, which is a button on the
Saved screen of the scan before it. To record: **Start**, tap the print (within 30 s), **Record**, 3 2 1, "Hold
upright and still" (2 s), then 60 s of scanning. It stops itself at 60 s, or tap **Stop**. Press **Send** on every
pass, each on its own, and keep the phone open on that screen until it has gone.

**Stationary + Flip pass.**
- Print in the middle of the sheet. Phone at 25 to 30 cm, the whole print in frame.
- One slow lap low (about 20 to 30 degrees above the table), then one lap high (about 60 degrees), looking into
  openings. About 30 s per lap; end where you started.
- Slow down on "Too fast"; move back on "Too close".
- Then **Flip pass**: turn the print over in the same place onto whatever side it rests on steadily, and do the same
  two laps.
- 03 Benchy: lay it on its side if upside down rocks.

**In hand.**
- Hold the print only by its grip zone: fingers there are left out of the score.
  - 01 control: the plain bottom band (lowest 9 mm);
  - 02 mechanical: the tang at the -x end;
  - 03 Benchy: the lower hull sides;
  - 04 thin parts: the tab;
  - 05 vase: stem and foot.
- Keep the phone still and turn and tilt the print through a full turn, then show the top and the underside.
- 05: give the small key in the rim one clear oblique view. It is the only thing that tells the vase's turns apart.

**Pilot first.** Record 01 Stationary + Flip pass and 01 In hand, send them, and wait for the check:
- `check_capture.py`: drops, depth, heat, delivered size;
- a look at the frames and the masks.

Only then record 02 to 05. A valid recording that today's pipeline fails on still belongs in the benchmark.

**Log as you go**, one line per Send (phone screen or paper): round, object, Stationary, Flip or In hand, and the
time. A Retake replaces the pass it retakes, so note it too. If calipers are at hand, measure each print's overall x,
y and z three times and keep the median. Fill a copy of `inspection_sheet.csv` per object, saved as
`composite_v2/measured/NN_name.csv`; the scorer picks it up. Photograph support scars or damage, because CAD
deviations there are print error, not scan error.

### Harness: `server/benchmarks/composite_bench.py`

Data: `~/ScanForgeServer/data/print_bench/composite_v2/`. Its docstring has the details.

```powershell
$py = "$env:USERPROFILE\ScanForgeServer\venv\Scripts\python.exe"
# freeze one uploaded pass (object from the operator's log; workflow, pass role, group from its manifest)
& $py server/benchmarks/composite_bench.py ingest <job-id> --object 02_mechanical --round 1
& $py server/benchmarks/composite_bench.py list
# score what the server made, then the tiers
& $py server/benchmarks/composite_bench.py run --tag prod-r1 --tier production
& $py server/benchmarks/composite_bench.py run --tag base-<commit> --tier full          # whole pipeline, cold
& $py server/benchmarks/composite_bench.py run --tag try-x --tier recon --base base-<commit> [--set k=v]
& $py server/benchmarks/composite_bench.py report --tags base-<commit>,try-x --out report.md
```

- **Mapping:** a scan is identified by the operator's log, the recording's capture group and pass ids, and its
  `thumb.jpg`, which a person checks. It is not identified by fitting shapes: a failed or partial model must not
  decide which print it shows. A pass is frozen as a byte copy of the job's recording folder with per-file
  SHA-256 (`files.json`) under `recordings/<scan_id>__<pass id>/`, a path that never changes. The ingest copy
  must hash equal to the job's folder, or nothing is ingested. A pass can be frozen only once (not under two
  rounds). `--replace REASON` supersedes the active row only after the new copy is verified.
- **Tiers:** `full` replays the frozen recordings through `scanforge_server.cli run` (needed for ingest,
  segmentation or frame-selection changes). `recon` runs `evaluate_job.py` on a full run's job folders into fresh
  folders, so it starts cold. `production` only scores the server's own models. Runs are serial (one GPU). A run
  refuses to start while the server has a job queued or running.
- **Scores:** rigid registration to the CAD, so a scale error shows. Headline numbers leave out the grip region:
  - accuracy and completeness, median and p90 in mm;
  - F-score at 1 and 2 mm;
  - size error from the free-scale fit;
  - `score_print.py` feature counts and errors.

  A failure, refusal or poor registration (rigid F@2mm < 0.3) stays a row. The vase is marked
  `ambiguous_orientation` until the scorer resolves its key.
- **Provenance:** `run.json` per run: commit, dirty flag, diff hash and `source.diff`, untracked files, package
  versions, scorer version, truth hashes. Each score records the hashes of the model, reference, manifest and
  caliper sheet. `ledger.jsonl` holds one line per tag and scan; `rescore` re-scores stored models after a scorer
  change and replaces those lines. A tag is never reused. `--resume` finishes an interrupted run only when the
  code, tier, base, settings and recordings are unchanged, and redoes unfinished scans in emptied folders. Models
  are picked by the server's own selector, so a model of an outdated dataset is not scored. A refusal is read from
  the job (`model.status: unavailable` and its reason).
- **Judging a change:** compare tags on the same recordings (`report`, Δ per scan with ✓/✗; size counts as
  better when it is closer to zero; rows from different recordings are never paired). A change counts only
  if it goes the same way on both rounds. Run a cold rerun of an unchanged revision once to see how much the
  pipeline itself varies. Two takes show a spread, not a statistical noise floor. Keep `run_suite.py --strict`
  (synthetic + regression cases) as the gate beside it.

Measured on 2026-12-01 (simulated scans; the reference scaled by 1.01, 0.15 mm noise, random pose):
- the size error came back as +1.04 % (mechanical) and +1.00 % (vase), with rigid F@2mm 1.0;
- scoring takes about 30 s per scan on the CPU.

Open: most features of 01, 03, 04 and 05 are `not_supported` by `score_print.py`; the vase key search; joined flip
models; the time a full run of 15 recordings takes (to be measured on the pilot).

## Not covered

Single-colour rigid prints cannot test colour texture and its misleading edges, gloss,
transparency or dark absorbing material, motion blur, lighting, hand occlusion (these are
recording conditions: vary them on one of these objects), camera pose accuracy (needs known
motion) or closed inner cavities (no image shows them).

An independent proposal for this set (GPT-6 Astra, 2026-11-11) agreed on the ladders and the
ambiguity objects and added three points that were adopted: the inspection sheet, the two
looks, and scoring features one by one. Its common registration strip was not adopted, for
the reason given under the rules. Its review of the built files found parts of `rock` and
`through_block` that started in mid-air, a dent region that missed half the dent, and stated
heights and angles that were off by up to 0.17 mm and 0.12 degrees; all are fixed and each
has a test.
