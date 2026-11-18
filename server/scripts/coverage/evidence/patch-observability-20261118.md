# Patch observability and reconstruction coverage

View diversity failed as an ordering of **final mesh completeness** on r1920. A fixed cue
based on repeatable texture and calibrated triangulation better predicted local support in the
saved stereo depth maps. The two outcomes separate what the recording supplies from what the
rest of the reconstruction pipeline preserves.

## Why r1920 fails

Both recordings render the same printed duck and lighting family. The shorter r1920 scan has
100 scan frames over 3.33 s, and fixture_b has 660 over 22 s. On r1920, green patches had a
median 60 usable measured views and 66 views passing the original gate with trusted SfM poses.
Red patches had 11 and 18 respectively. Green patches also had stronger corners, a larger
projected footprint, and more frontal incidence. Missing the ordinary capture cues does not
explain the green group's worse result.

| r1920 region | Red within 1 mm | Yellow within 1 mm | Green within 1 mm |
|---|---:|---:|---:|
| Body | 60.0% | 82.4% | 69.6% |
| Hat | 51.4% | 9.9% | 5.3% |
| Cape | 45.5% | 21.2% | 21.4% |

The inversion occurs within individual regions. In the saved r1920 stereo maps, 58.8% of green
hat samples and 68.0% of green cape samples had at least three visible depths within 2 mm of
truth. The final mesh had 21.5% and 86.4% within 2 mm on those groups. For the cape the red mesh
is closer despite far fewer close stereo samples in its eligible crops (10.7%). This both
exposes a mismatch between the labels and real stereo opportunity and cautions against
interpreting an output-only label as the available information in an input patch.

The saved r1920 output report flagged a stereo/outline contradiction and restored some outline
support, leaving 63.2% silhouette-supported and 36.8% stereo-supported vertices. In the
pose-aligned evaluation, its dimensions are 107.9 × 87.6 × 72.2 mm for the actual
70.3 × 60.0 × 79.7 mm object. F@1 mm is 0.402 versus 0.769 for fixture_b. This is evidence of
systematic shape error under the shorter capture and its saved reconstruction settings.
The trusted poses' p90 object displacement was 1.12 mm on r1920 and 2.70 mm on fixture_b,
so pose alignment error alone does not explain the differences. The saved results do not
identify how much each stereo or surface-fitting choice contributed.

## Fixed measurement rules

The same rules run on both saved captures. Each samples 50,000 area-uniform true mesh points.
Truth identifies the rendered observations of a sampled patch, supplies the pose gauge, and
scores accuracy. Local candidate cues come from the corresponding rendered pixels and depth
neighborhoods. This ideal association controls the experiment and leaves real tracker and
patch-association errors for a separate test.

1. Measure the luma gradient tensor in a 7 × 7 neighborhood on the 960-pixel-wide image.
   Use observed depth, a depth-derived normal, and calibrated projection derivatives to turn
   texture into normal-direction triangulation uncertainty. Use fixed noise assumptions of
   2 luma codes and a 0.45 px floor. Require a projected footprint of at least 2 px/mm².
2. Keep at most six past observations per patch. Pair observations with 8–35° angular
   separation and at least a 10 mm metric baseline. Measure repeatability on a 3 × 3 mm tangent
   patch, sampled at 25 locations. Reject pairs under 0.85 normalized correlation. The rate
   variant inflates uncertainty when repeatable pairs are uncommon across independent
   sampled cameras.
3. Use the same physical cutoffs of 1 mm and 2 mm on estimated normal uncertainty for green
   and yellow. Use red for observed samples that lack a qualifying pair. A separate diagnostic
   adds measured raw depth scatter under the archived trusted pose stream. This diagnostic
   conditions on the saved pose solve and keeps it separate from the image-based test.

## Results

Each table cell lists red, yellow, and green in order. The final mesh test uses the fixed-scale
camera alignment from the original replay.

| Fixed rule | r1920 within 1 mm | r1920 within 2 mm | fixture_b within 1 mm | fixture_b within 2 mm |
|---|---|---|---|---|
| Original angle grades | 52.3, 54.2, 39.7% | 78.6, 83.9, 80.0% | 41.7, 54.6, 86.2% | 74.4, 82.7, 97.1% |
| Texture and triangulation | 54.3, 49.2, 47.4% | 79.7, 77.7, 81.1% | 46.6, 67.0, 82.5% | 78.6, 86.1, 95.4% |
| Add patch repeatability | 48.5, 41.5, 50.4% | 78.4, 77.4, 83.7% | 66.3, 75.6, 88.7% | 88.4, 93.2, 97.6% |
| Add an independent repeatability rate | 47.6, 41.8, 52.5% | 78.2, 80.8, 84.2% | 68.4, 80.4, 91.7% | 89.8, 94.0, 98.4% |
| Include the archived-pose depth scatter diagnostic | 55.9, 38.3, 36.3% | 81.4, 77.6, 79.5% | 67.4, 85.2, 90.5% | 89.3, 96.8, 97.5% |

The fixed repeatability-rate rule gives monotonic 2 mm completeness in both, while r1920 still
fails the 1 mm ordering. On measured patches alone the continuous repeatability-based score's
r1920 AUROC for final 1 mm/2 mm completeness is 0.519/0.567, versus 0.454/0.513 for angle grades.
The improvement is too small to use as a final-mesh forecast.

For **local stereo support**, evaluate only measured patches with at least three opportunities
inside the saved stereo crops. The outcome is at least three saved geometric stereo depths
within 2 mm of the correct axial depth. The continuous texture/triangulation score with
repeatability improves AUROC from **0.590 to 0.772** on r1920, and from **0.564 to 0.807** on
fixture_b. The 1 mm support AUROCs move from 0.552 to 0.580 and from 0.559 to 0.821. Repeated
texture plus calibrated conditioning is a useful cue for available local stereo evidence in these
captures. Independent real recordings, live pose drift, illumination changes, and a phone cost
test are still needed before using it as an additional capture-quality signal.

## Reproduce

Use the local raw directories and saved reconstruction paths from the
[original coverage replay](README.md#reproduce). This adds a read-only audit of the saved
geometric stereo depths. It uses existing renders and reconstructions.

```sh
python server/scripts/coverage/research/patch_observability.py RAW RECON --repeatability --stereo-audit --out RESULTS.json
```
