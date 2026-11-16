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

Per-feature measurement (plane fits, sphere fits, hole depths from `features`) is not
written yet; the manifest holds what it needs.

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
