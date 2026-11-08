# Historical refine setup and test evidence

These frozen snapshots were moved out of the implementation directory without changing
their contents. They record past environments and tests; they are not live probes or
physical-accuracy validation. See the [engine guide](../README.md) for current commands.

| Snapshot | SHA-256 |
|---|---|
| [dpkg-packages.txt](dpkg-packages.txt) | `1f893e2d21e8d78a296d87ed4643159866299dd8398557d0a404052a624cf8ef` |
| [pip-freeze.txt](pip-freeze.txt) | `ec7aceed890d560544416d7e64c3789dc75bc17316342c1d9b3b971f5210d782` |
| [probe-final.json](probe-final.json) | `3026b00209aadcca145dde472689781a3c98760a97f5e2358be802b248797860` |
| [probe.json](probe.json) | `21a6d729a861bcbce184a17fa942e915e51001819c1ab561e91658a0f8326d3e` |

Package inventories are historical environment records. Follow the Dockerfile and setup
instructions to build an engine. Fresh outputs at the former paths are ignored by Git;
do not overwrite these snapshots when running a new experiment.
