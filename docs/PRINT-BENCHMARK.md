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
