# Coverage replay evidence

Each synthetic run sampled 50,000 points uniformly by area on the true object mesh. Rendered depth and target labels determined visibility, and successive true projections and the render shutter estimated motion blur. The reconstruction aligned to the true coordinate frame using corresponding camera poses with a rigid transform in metres. The same thresholds were applied across both default runs. Each table entry gives the share of samples within the error bound in red, yellow, and green order.

| Synthetic recording | Scan frames | Within 1 mm | Within 2 mm | Monotonic at both bounds |
|---|---:|---:|---:|---|
| [Full-turn printed fixture](synthetic-fixture-b.json) | 660 | 41.7%, 54.6%, 86.2% | 74.4%, 82.7%, 97.1% | Yes |
| [1920 printed fixture](synthetic-r1920.json) | 100 | 52.3%, 54.2%, 39.7% | 78.6%, 83.9%, 80.0% | No |
| [1920 fixture, 45° maximum incidence](synthetic-r1920-incidence45.json) | 100 | 59.9%, 33.4%, 39.4% | 87.2%, 78.0%, 70.9% | No |
| [1920 fixture, 10° minimum separation](synthetic-r1920-angle10.json) | 100 | 44.4%, 57.9%, 48.2% | 69.3%, 84.8%, 82.6% | No |

The default uses 70° maximum incidence, 25° minimum view separation and 1 cm minimum camera baseline. The last two rows are exploratory one-factor ablations on the same fixture. A threshold fit would need a holdout with different captures. The current state measure indicates view diversity. The shorter fixture failed the proposed reconstruction-completeness test.

The [Build 16 in-hand replay](bundle-build16.json) used trusted offline SfM poses, the PC's prepared focus masks, recorded ROI blur estimates, and an explicit 0.21–0.32 m focus-range assumption because the recording predates focus telemetry. The shares of red, yellow, and green 1 cm voxels containing stereo-supported reconstruction vertices were 19.3%, 32.8%, and 62.6%. The median counts were 0, 0, and 21 vertices per voxel. These results measure agreement with the reconstruction's labelled vertex support and depend on its tessellation. The replay used offline pose and mask inputs. Live tracking quality and device timing require new phone recordings.

## Reproduce

Run from the repo root with the ScanForge server Python environment. Point the source paths at the original local recordings and saved reconstructions.

```powershell
$experiments = "$env:USERPROFILE/ScanForgeServer/data/experiments"
$r1920 = "$experiments/preprint-20261118/synth4k"
$recon = "$experiments/recon-20261110"
$replay = "server/scripts/coverage/replay.py"

python $replay synthetic "$r1920/r1920/raw" --reconstruction "$r1920/recon/r1920"
python $replay synthetic "$r1920/r1920/raw" --reconstruction "$r1920/recon/r1920" --max-incidence-deg 45
python $replay synthetic "$r1920/r1920/raw" --reconstruction "$r1920/recon/r1920" --min-angle-deg 10
python $replay synthetic "$recon/synthetic/fixture_b/raw" --reconstruction "$recon/work/fixture_bpreprint_20261118"
python $replay bundle "$recon/jobs/20261110-150300-da36b2" --reconstruction "$recon/work/build16_stereopreprint_20261118" --target focus --focus-range 0.21 0.32
```
