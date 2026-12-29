# Original observation inputs

These files are the saved input arrays used in the numerical experiments, not reconstructed model histories. From the repository root, run `sha256sum -c inputs.sha256` to verify the file contents.

| Example | Observed data | Acquisition |
| --- | --- | --- |
| Three-layer medium | [controlled_observations.npz](Case01_ThreeLayer/data/controlled_observations.npz), `observation` | 1 source × 14 receivers × 66 samples. The native launcher's [grid archive](Case01_ThreeLayer/data/grid_diagnostic.npz) and [window selection](Case01_ThreeLayer/data/window_gate.json) yield exactly the same traces. [Coordinates and sample times](Case01_ThreeLayer/data/acquisition_coordinates_m.npz) are in metres and seconds. |
| Elastic circular inclusion | [observations.npz](Case02_Circle/data/observations.npz), `observed` | 5 sources × 14 receivers × 145 samples × 2 components; the file also contains initial and reference models and acquisition coordinates. |
| Square inclusion with noise | [Seven data sets](Case03_SquareNoise/data/) | Each directory contains the original `controlled_observations.npz`, its `observation_protocol.json`, and the actual `noise_arrays.npz`. `sparse` is used in inversion (5 × 14 × 66); `held` and `test` are independent evaluation arrays (each 2 × 27 × 66). [Acquisition indices](Case03_SquareNoise/data/acquisition.npz) are shared. |

The square conditions are clean, 5% noise (seeds 31211–31213) and 10% noise (seeds 31221–31223). For Marmousi, see [environment and input setup](ENVIRONMENTS.md#4-marmousi) and [data sources](DATA_SOURCES.md).
