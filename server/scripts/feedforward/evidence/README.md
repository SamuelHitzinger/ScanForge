# Historical feedforward setup and test evidence

These frozen snapshots were moved out of the implementation directory without changing
their contents. They record past environments and tests; they are not live probes or
physical-accuracy validation. See the [engine guide](../README.md) for current commands.

| Snapshot | SHA-256 |
|---|---|
| [full-suite-code-after.txt](full-suite-code-after.txt) | `826c068af11e441b5c8c593bf684a44812a489f019ac370b289c2f2529f097a4` |
| [full-suite-code-before.txt](full-suite-code-before.txt) | `826c068af11e441b5c8c593bf684a44812a489f019ac370b289c2f2529f097a4` |
| [image-ids.txt](image-ids.txt) | `25c7e1159755b20dee7492f8147ccf1f2d22842d426d183f112685b26e7250d7` |
| [infer-api-inspection.txt](infer-api-inspection.txt) | `b7937f1f3a8319356ed30e002e91271ae2ec38e36e1cebacae64cf33761a7771` |
| [pip-freeze.txt](pip-freeze.txt) | `5ff429e4c7023884091ffa3bd815f60480c1a8f18998dbf86ef9ee8a89f01d3f` |
| [postprocess-api-inspection.txt](postprocess-api-inspection.txt) | `76a420c54b58b2b070ef3792e5f60a9a2cc2f6ecd20523e86dc3e6fe69c7ba07` |
| [probe-mapanything-final.json](probe-mapanything-final.json) | `ece9a2614ffe59ac39b667bf76794bf0c431ed5fab6eb50fe7f4a20a8776785e` |
| [probe-mast3r_slam.json](probe-mast3r_slam.json) | `fe60844d1b364ce8655adf522b687f28c14f1e6d24d94abe089f1a3950da9be9` |
| [probe-trellis.json](probe-trellis.json) | `30d78bc6088945e81abc5255b7c6b5e585eb909e1b4fc73d30d438d2376fc518` |
| [probe-vggt.json](probe-vggt.json) | `bd2ca6d0e669e78a87f58731c509d85ed9e31145ecfb0fdb814b4b9157986d02` |

Package inventories are historical environment records. Follow the Dockerfile and setup
instructions to build an engine. Fresh outputs at the former paths are ignored by Git;
do not overwrite these snapshots when running a new experiment.
