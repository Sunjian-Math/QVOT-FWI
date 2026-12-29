# Data and software sources

The three-layer, elastic circle and square-noise examples are the authors' synthetic controlled acquisitions. The mechanism tests use controlled synthetic/native-source evaluations. No field-data experiment is claimed. The [original acquisition inputs](OBSERVATIONS.md) are provided in the case directories and the linked data release. Computed inversion archives are kept separately.

## Marmousi

The Marmousi example derives from the [SWEEP multiscale acoustic FWI notebook](https://sweepx.deepwave.group/solver/notebooks/fwi/03_fwi_multiscale/). The [SWEEP dataset guide](https://sweepx.deepwave.group/solver/user-guide/datasets/marmousi/) attributes the model to AGL, University of Houston, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [model source](https://doi.org/10.5281/zenodo.23469300), [Martin, Wiley and Marfurt (2006)](https://doi.org/10.1190/1.2172306), and [Versteeg (1994)](https://doi.org/10.1190/1.1437051). The model was sampled on the project’s 25 m grid to construct the initial/reference models and to generate the observations for the stated acquisition.

## Software

The [SWEEP upstream software license](https://github.com/DeepWave-KAUST/sweep/blob/dev/LICENSE) is MIT; see [THIRD_PARTY_SWEEP_MIT_NOTICE.txt](THIRD_PARTY_SWEEP_MIT_NOTICE.txt). The retained pocketfft license is distributed with its code. Other third-party historical source and data terms should be confirmed before external redistribution. No blanket license for the authors' code is granted in this repository.

The per-case configuration files and environment records identify the numerical dependencies.
