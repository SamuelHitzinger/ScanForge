# Historical edgetam setup and test evidence

These frozen snapshots were moved out of the implementation directory without changing
their contents. They record past environments and tests; they are not live probes or
physical-accuracy validation. See the [engine guide](../README.md) for current commands.

| Snapshot | SHA-256 |
|---|---|
| [community_result.json](community_result.json) | `f130b391ab0f12b8321ca4d8bc692b725591f94bba0717b7755252ea3e91095e` |
| [conversion_result.json](conversion_result.json) | `4108d2aa2871c90c097078ab4493da374eeeb4bf4330d9b3fa2b7ff6c2d12ea5` |
| [installed.txt](installed.txt) | `5e95f9f43f5beaa2cbef2d7a1daa346f4c1f907da427e62266af521cd4eef45c` |
| [models-route-tests.txt](models-route-tests.txt) | `3efbc17846568877915fae8a2b12388971a11c6929c4c3a0d92cd8e9c7468270` |
| [server-suite.txt](server-suite.txt) | `6724984b350bedf2d1eeb14ce5cb7ce27b4cc9b93fab5bda05ba812bb1183899` |

Package inventories are historical environment records. Follow the Dockerfile and setup
instructions to build an engine. Fresh outputs at the former paths are ignored by Git;
do not overwrite these snapshots when running a new experiment.
