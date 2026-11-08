# Historical bundlesdf setup and test evidence

These frozen snapshots were moved out of the implementation directory without changing
their contents. They record past environments and tests; they are not live probes or
physical-accuracy validation. See the [engine guide](../README.md) for current commands.

| Snapshot | SHA-256 |
|---|---|
| [dpkg-packages.txt](dpkg-packages.txt) | `988b19b16cf18e223a519a0c63e531ed48729ba651e83d71e521de753f343a00` |
| [environment-probe.json](environment-probe.json) | `65ad9bc4f6c76521c32e9135a36f439411cb44a91a706f3d7819393e69f6c81d` |
| [pip-freeze.txt](pip-freeze.txt) | `e3acabbf772b2849f6081f66235aa79224ffc075ac0ebfb668f4422ed0108f68` |
| [smoke-evaluation-split.json](smoke-evaluation-split.json) | `fe2db6552d85e29fedcd661f01656b00386b355b03b42dd34ec024a59296f808` |
| [smoke-gt-meta.json](smoke-gt-meta.json) | `f30f7885bfb84ae1d1d404f02d7a93e3cd3cd3936c5247b18e2bd5a92e7052f3` |
| [smoke-gt-poses.json](smoke-gt-poses.json) | `95a0e3356c9ca44dde91b500b28e7934e048bcf35754a39a6bfc83934ab40c06` |
| [smoke-result.json](smoke-result.json) | `756b5c76101801ec13da96bb99dc6efe0dfb2a71450121e1a965e01fc404d2b3` |
| [synthetic-run-4-memory.csv](synthetic-run-4-memory.csv) | `2587b86663e375aca550946f79748bfae50f8ecbfaf6d4020d9867c28d326053` |
| [synthetic-run-5-memory.csv](synthetic-run-5-memory.csv) | `206a3e2eb2a1edc05cb64b337390ba0242052b1bc80e5091185638546a5ffd40` |

Package inventories are historical environment records. Follow the Dockerfile and setup
instructions to build an engine. Fresh outputs at the former paths are ignored by Git;
do not overwrite these snapshots when running a new experiment.
