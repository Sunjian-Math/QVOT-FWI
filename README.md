![QVOT-FWI workflow](assets/qvot-fwi-banner.png)

## Introduction

QVOT uses scale-invariant polarity lifting and an observation-weighted acquisition graph to compare waveform data while retaining relative amplitudes. It combines graph-based misfit and adjoint-state gradients with multiscale optimization for acoustic and elastic full-waveform inversion (FWI).

## Installation

Clone this repository and install the CPU utilities and plotting dependencies:

```bash
git clone https://github.com/Sunjian-Math/QVOT-FWI.git
cd QVOT-FWI
python -m pip install -r requirements-cpu.txt
```

The GPU examples use case-specific environments:

| Examples | Environment |
| --- | --- |
| Three-layer and square | PyTorch 2.0.1 · CUDA 11.7 |
| Elastic circle | PyTorch 2.6.0 · CUDA 12.6 · Deepwave 0.0.24 |
| Marmousi | PyTorch 2.6.0 · CUDA 12.6 · SWEEP |

See [original observation arrays](OBSERVATIONS.md), [environment and input setup](ENVIRONMENTS.md) for each example, and [data and software notes](DATA_SOURCES.md) for provenance.

### Run an example

Inspect the launch command:

```bash
python run.py --case layer --method QVOT --out ../layer
```

With matching inputs and a valid method configuration, launch the inversion into a new output directory:

```bash
python run.py --case layer --method QVOT --archive /path/to/inputs.zip --out ../layer --execute
```

Use `--case` to choose `layer`, `circle`, `square`, or `marmousi`. For square noise realizations, see the available [conditions](Case03_SquareNoise/config/cases.json).

## Examples

| Example | Code |
| --- | --- |
| Waveform time shifts | [Waveform geometry](Mechanism_Experiments/waveform_geometry/) |
| Acquisition-graph coupling and relative gains | [Graph geometry](Mechanism_Experiments/graph_geometry/) |
| Three-layer medium | [Case 1](Case01_ThreeLayer/) |
| Elastic circular inclusion (P- and S-wave velocities) | [Case 2](Case02_Circle/) |
| Square inclusion with noise | [Case 3](Case03_SquareNoise/) |
| Marmousi | [Case 4](Case04_Marmousi/) |

### Square inclusion with noise

![Square inclusion: four methods under clean data, 5% noise and 10% noise](visualization/figures/Fig11_SquareNoise_Comparison.png)

Each noisy row shows the first realization (R1), shared by all four methods. The [RMSE comparison](visualization/figures/Fig12_Square_RMSE_by_Realization.pdf) includes clean data and all six noisy realizations. See the [paper figures](visualization/figures/) and the [plotting script](visualization/code/plot_square_noise.py).

## Software and data

Third-party software and model attributions are listed in [DATA_SOURCES.md](DATA_SOURCES.md). The retained [SWEEP license notice](THIRD_PARTY_SWEEP_MIT_NOTICE.txt) applies to the corresponding third-party software.
