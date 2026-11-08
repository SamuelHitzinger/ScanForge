# Historical foundationpose setup and test evidence

These frozen snapshots were moved out of the implementation directory without changing
their contents. They record past environments and tests; they are not live probes or
physical-accuracy validation. See the [engine guide](../README.md) for current commands.

| Snapshot | SHA-256 |
|---|---|
| [base-pip-freeze.txt](base-pip-freeze.txt) | `e3acabbf772b2849f6081f66235aa79224ffc075ac0ebfb668f4422ed0108f68` |
| [dpkg-packages.txt](dpkg-packages.txt) | `988b19b16cf18e223a519a0c63e531ed48729ba651e83d71e521de753f343a00` |
| [geometric-measurements.json](geometric-measurements.json) | `dab6497d0bd89503bb94c1e732251278db7eb8567b9821f5c698bb35a0013a6a` |
| [installed-delta.json](installed-delta.json) | `247032155b86f057cd58b7be47a42fa560ef6cabd75541bf31c40cd9254d2eb4` |
| [pip-freeze.txt](pip-freeze.txt) | `27422a0fe86358d4fc7cc50340d31a3c193533936edb571fc2cb7560a55eb5cc` |
| [probe.json](probe.json) | `f41ece44380e29e0334e905c2ca47189d96d94c1491115416da4549dff45325c` |
| [regrip-join-measurement.json](regrip-join-measurement.json) | `f03fe436ed5acbba7d8124d81dbeb8479a3ae727e35dbd1b2f37ff9b198c3bd8` |
| [setdown-join-measurement.json](setdown-join-measurement.json) | `6167b7a315b46c736c4f2cc5c8412504021295441dd223879d5e642c3adbb81b` |
| [smoke.json](smoke.json) | `0a5635616b3a3fdba3779c883236a6f2a9eef3da424245c82d3e41e6c2969adf` |
| [verification-snapshot.json](verification-snapshot.json) | `9f17e590cc1604efbf09b77e37073335aafbd0c6be7f801a3d838a720452c6fa` |

Package inventories are historical environment records. Follow the Dockerfile and setup
instructions to build an engine. Fresh outputs at the former paths are ignored by Git;
do not overwrite these snapshots when running a new experiment.
