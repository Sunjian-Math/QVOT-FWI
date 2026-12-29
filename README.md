![QVOT-FWI workflow](assets/qvot-fwi-banner.png)

## Introduction

QVOT uses scale-invariant polarity lifting and an observation-weighted acquisition graph to compare waveform data while retaining relative amplitudes. It combines graph-based misfit and adjoint-state gradients with multiscale optimization for acoustic and elastic full-waveform inversion (FWI).

The [loss functions](losses/) include QVOT, normalized least squares (NL₂), graph-space optimal transport (GSOT), and vector-valued unbalanced optimal transport (VUOT).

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

For dependencies and input sources, see [data and software notes](DATA_SOURCES.md) and the configuration directories for each example.

### Run an example

Inspect the launch command:

```bash
python run.py --case layer --method QVOT --out ../layer
```

With matching inputs and a valid method configuration, launch the inversion into a new output directory:

```bash
python run.py --case layer --method QVOT --archive /path/to/inputs.zip --out ../layer --execute
```

Use `--case` to choose `layer`, `circle`, `square`, or `marmousi`; use `--method` to choose `QVOT`, `NL2`, `GSOT`, or `VUOT`. For square noise realizations, see the available [conditions](Case03_SquareNoise/config/cases.json).

## Examples

### Mechanism tests

| Test | Code | Results |
| --- | --- | --- |
| Waveform time shifts | [Waveform geometry](Mechanism_Experiments/waveform_geometry/) | [Objective functions](visualization/figures/Fig01_Mechanism_Multievent.pdf) · [Polarity decomposition](visualization/figures/Fig02_Mechanism_QVOT_CommonPolarization.pdf) |
| Acquisition-graph coupling and relative gains | [Graph geometry](Mechanism_Experiments/graph_geometry/) | [Weak coupling](visualization/figures/Fig03_Graph_Coarse_Limit.pdf) · [Relative gains](visualization/figures/Fig04_Controlled_Shot_Gain.pdf) |

### Acoustic FWI

| Example | Code | Results |
| --- | --- | --- |
| Three-layer medium | [Case 1](Case01_ThreeLayer/) | [Velocity fields](visualization/figures/Fig07_Layered_velocity_fields.pdf) · [Profiles](visualization/figures/Fig08_Three_Layer_Profiles.pdf) |
| Square inclusion with noise | [Case 3](Case03_SquareNoise/) | [NL₂ and GSOT](visualization/figures/Fig11_SquareNoise_NL2_GSOT.pdf) · [VUOT and QVOT](visualization/figures/Fig12_SquareNoise_VUOT_QVOT.pdf) · [RMSE](visualization/figures/Fig13_Square_RMSE_by_Realization.pdf) |
| Marmousi | [Case 4](Case04_Marmousi/) | [Velocity fields](visualization/figures/Fig14_Marmousi_Four_Methods.pdf) · [Profiles](visualization/figures/Fig15_Marmousi_Fixed_Profiles.pdf) |

### Elastic FWI

| Example | Code | Results |
| --- | --- | --- |
| Circular inclusion (P- and S-wave velocities) | [Case 2](Case02_Circle/) | [Velocity fields](visualization/figures/Fig09_Circle_Models.pdf) · [Profiles](visualization/figures/Fig10_Circle_Central_Sections.pdf) |

<p align="center">
  <a href="visualization/figures/Fig09_Circle_Models.pdf">
    <img src="visualization/figures/Fig09_Circle_Models.png" alt="Elastic circular inclusion: P- and S-wave velocity models" width="550">
  </a>
</p>

More result figures and plotting scripts are in [visualization](visualization/). Numerical acquisition inputs and inversion output archives are handled separately.

## Software and data

Third-party software and model attributions are listed in [DATA_SOURCES.md](DATA_SOURCES.md). The retained [SWEEP license notice](THIRD_PARTY_SWEEP_MIT_NOTICE.txt) applies to the corresponding third-party software.
