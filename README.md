# QVOT-FWI

![QVOT-FWI workflow and acquisition-graph data geometry](assets/qvot-fwi-banner.png)

**Quotient vector-valued optimal transport on acquisition graphs for full-waveform inversion**

Jian Sun · Wenshuai Wang · Fei Dong · Hongting Yuan

[Method](#method) · [Experiments](#experiments) · [Quick Start](#quick-start) · [Repository](#repository)

## Method

Quotient vector-valued optimal transport (QVOT) combines a scale-invariant polarity lift with an observation-weighted acquisition graph. It removes a common positive gain while retaining relative waveform amplitudes and polarity. An inverse-Laplacian energy measures residuals on the acquisition graph.

For observed data `d` and predicted data `y`, define `p = ρ(d)` and `v = ρ(y) − p`.

```math
\Phi_d(y)=\frac12 v^\mathsf{T} B(p)^\dagger v,\qquad B(p)=D W(p)D^\mathsf{T}.
```

QVOT accounts for weak graph coupling and supports model-space sensitivity analysis. The objective is integrated with adjoint-state gradients and multiscale optimization in both acoustic and elastic FWI.

## Experiments

The numerical examples compare QVOT, normalized least squares (NL₂), graph-space optimal transport (GSOT), and vector-valued unbalanced optimal transport (VUOT).

| Example | Wave model | Source | Results |
| --- | --- | --- | --- |
| Three-layer medium | Acoustic | [Case 1](Case01_ThreeLayer/) | [Velocity fields](visualization/figures/Fig07_Layered_velocity_fields.pdf) · [Profiles](visualization/figures/Fig08_Three_Layer_Profiles.pdf) |
| Circular inclusion | Elastic (P/S velocity) | [Case 2](Case02_Circle/) | [Velocity fields](visualization/figures/Fig09_Circle_Models.pdf) · [Profiles](visualization/figures/Fig10_Circle_Central_Sections.pdf) |
| Square inclusion | Acoustic, with and without noise | [Case 3](Case03_SquareNoise/) | [NL₂/GSOT](visualization/figures/Fig11_SquareNoise_NL2_GSOT.pdf) · [VUOT/QVOT](visualization/figures/Fig12_SquareNoise_VUOT_QVOT.pdf) · [RMSE](visualization/figures/Fig13_Square_RMSE_by_Realization.pdf) |
| Marmousi | Acoustic | [Case 4](Case04_Marmousi/) | [Velocity fields](visualization/figures/Fig14_Marmousi_Four_Methods.pdf) · [Profiles](visualization/figures/Fig15_Marmousi_Fixed_Profiles.pdf) |

[Mechanism experiments](Mechanism_Experiments/) examine waveform time shifts, relative amplitudes and weak graph coupling. Result figures and plotting scripts are in [visualization/](visualization/).

## Quick Start

### Environment

Use the software environment corresponding to each example.

| Example | Main software |
| --- | --- |
| Three-layer and square | PyTorch 2.0.1 · CUDA 11.7 |
| Elastic circle | PyTorch 2.6.0 · CUDA 12.6 · Deepwave 0.0.24 |
| Marmousi | PyTorch 2.6.0 · CUDA 12.6 · SWEEP |

See the case-specific configurations and [data and software sources](DATA_SOURCES.md) for dependencies and provenance.

### Run

From the repository root, inspect a launch plan:

```bash
python run.py --case layer --method QVOT --out ../layer
```

For native inversion, prepare the required acquisition and model inputs, supply the method configuration expected by the driver, and use a fresh output directory outside the repository.

```bash
python run.py --case layer --method QVOT --archive /path/to/inputs.zip --out ../layer --execute
```

Case options: `layer`, `circle`, `square`, `marmousi`.

Method options: `QVOT`, `NL2`, `GSOT`, `VUOT`. The launcher validates required configuration values before execution. For the square example, choose the desired realization using `--condition` (see [cases.json](Case03_SquareNoise/config/cases.json)); its default is `formal_clean`.

### Configurations

- [Three-layer settings](Case01_ThreeLayer/config/methods.json)
- [Elastic circle settings](Case02_Circle/config/comparators.json)
- [Square-noise settings](Case03_SquareNoise/config/rule_and_methods.json)
- Marmousi: [QVOT](Case04_Marmousi/config/QVOT.json), [NL₂](Case04_Marmousi/config/NL2.json), [GSOT](Case04_Marmousi/config/GSOT.json), [VUOT](Case04_Marmousi/config/VUOT.json)

The independent mathematical objective implementations are in [losses/](losses/). The case drivers retain their native numerical implementations and acceleration paths.

## Repository

```text
QVOT-FWI/
├── assets/
├── losses/
├── Case01_ThreeLayer/
├── Case02_Circle/
├── Case03_SquareNoise/
├── Case04_Marmousi/
├── Mechanism_Experiments/
├── visualization/
├── DATA_SOURCES.md
└── run.py
```

This repository contains source code, configurations, and result figures. Numerical acquisition inputs and inversion outputs are stored separately.
