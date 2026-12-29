# QVOT-FWI

![QVOT-FWI workflow and acquisition-graph data geometry](assets/qvot-fwi-banner.png)

**Quotient vector-valued optimal transport on acquisition graphs for full-waveform inversion**

Jian Sun · Wenshuai Wang · Fei Dong · Hongting Yuan

[Method](#method) · [Experiments](#experiments) · [Quick Start](#quick-start) · [Repository](#repository) · [Citation](#citation)

## Method

Quotient vector-valued optimal transport (QVOT) combines a scale-invariant polarity lift with an observation-weighted acquisition graph. It removes a common positive gain while retaining relative waveform amplitudes and polarity. An inverse-Laplacian energy measures residuals on the acquisition graph.

For observed data `d` and predicted data `y`, define `p = ρ(d)` and `v = ρ(y) − p`.

```math
\Phi_d(y)=\frac12 v^\mathsf{T} B(p)^\dagger v,\qquad B(p)=D W(p)D^\mathsf{T}.
```

The manuscript examines weak graph coupling, Gauss–Newton curvature and a sufficient local descent condition for prescribed waveform displacements. The objective is integrated with adjoint-state gradients and multiscale optimization in both acoustic and elastic FWI.

## Experiments

The numerical examples compare QVOT, normalized least squares (NL₂), graph-space optimal transport (GSOT), and vector-valued unbalanced optimal transport (VUOT).

| Example | Wave model | Source | Results |
| --- | --- | --- | --- |
| Three-layer medium | Acoustic | [Case 1](Case01_ThreeLayer/) | [Velocity fields](Paper_Presentation/figures/Fig07_Layered_velocity_fields.pdf) · [Profiles](Paper_Presentation/figures/Fig08_Three_Layer_Profiles.pdf) |
| Circular inclusion | Elastic (P/S velocity) | [Case 2](Case02_Circle/) | [Velocity fields](Paper_Presentation/figures/Fig09_Circle_Models.pdf) · [Profiles](Paper_Presentation/figures/Fig10_Circle_Central_Sections.pdf) |
| Square inclusion | Acoustic, with and without noise | [Case 3](Case03_SquareNoise/) | [NL₂/GSOT](Paper_Presentation/figures/Fig11_SquareNoise_NL2_GSOT.pdf) · [VUOT/QVOT](Paper_Presentation/figures/Fig12_SquareNoise_VUOT_QVOT.pdf) · [RMSE](Paper_Presentation/figures/Fig13_Square_RMSE_by_Realization.pdf) |
| Marmousi | Acoustic | [Case 4](Case04_Marmousi/) | [Velocity fields](Paper_Presentation/figures/Fig14_Marmousi_Four_Methods.pdf) · [Profiles](Paper_Presentation/figures/Fig15_Marmousi_Fixed_Profiles.pdf) |

[Mechanism experiments](Mechanism_Experiments/) examine waveform time shifts, relative amplitudes and weak graph coupling. Manuscript result figures and plotting scripts are in [Paper_Presentation/](Paper_Presentation/).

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
├── Paper_Presentation/
├── DATA_SOURCES.md
├── References.bib
└── run.py
```

This repository contains source code, environment and configuration files, and manuscript figures. Numerical acquisition inputs and computed inversion archives are handled separately.

## Citation

Jian Sun, Wenshuai Wang, Fei Dong, and Hongting Yuan. *Quotient vector-valued optimal transport on acquisition graphs for full-waveform inversion*. Manuscript.

See [References.bib](References.bib) for the associated literature and [DATA_SOURCES.md](DATA_SOURCES.md) for software and data acknowledgments.
