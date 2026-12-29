# Environments and inputs

The four inversion examples use native GPU implementations. The historical numerical experiments used NVIDIA GeForce RTX 4090 GPUs. Install the matching CUDA-enabled PyTorch build before executing a GPU example. Use separate environments when the pinned versions differ.

Install the CPU mechanism-test and plotting utilities with:

```bash
python -m pip install -r requirements-cpu.txt
```

This is the CPU utility environment, not a complete CUDA environment. Check the active GPU setup before launching:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## 1. Three-layer medium

- Recorded runtime: PyTorch 2.0.1+cu117, CUDA 11.7, NumPy 1.24.1, SciPy 1.14.1, scikit-image 0.24.0, Numba 0.58.1 (compatible replay dependency).
- Environment: [software_environment.json](Case01_ThreeLayer/config/software_environment.json) and [requirements-replay.txt](Case01_ThreeLayer/code/requirements-replay.txt). The latter lists scientific Python dependencies; install CUDA-enabled PyTorch separately.
- Entry point: [replay.py](Case01_ThreeLayer/code/replay.py).
- Inputs: use the [original observations and matching grid, acquisition and window files](Case01_ThreeLayer/data/), with the supplied [protocol](Case01_ThreeLayer/config/protocol.json) and [settings](Case01_ThreeLayer/config/methods.json).

## 2. Elastic circular inclusion

- Documented setup: PyTorch 2.6.0 with CUDA 12.6 and Deepwave 0.0.24. The elastic solver uses float64 CUDA propagation, NumPy and SciPy. A separate exact Python/NumPy/SciPy version record for this example is not included.
- Install the compatible Deepwave version in the CUDA environment, e.g. `python -m pip install deepwave==0.0.24`. The optional C acceleration path builds its shared library with gcc and FFTW3 (`libfftw3.so.3`); the QVOT path uses Deepwave and SciPy.
- Entry point: [run_elastic.py](Case02_Circle/code/run_elastic.py).
- Inputs: use the archived two-component [data/observations.npz](Case02_Circle/data/observations.npz) containing the observations, initial velocity model, source and receiver coordinates. The code checks the original observation identity and rebuilds the coarse starting checkpoint in the default fresh-run workflow.

## 3. Square inclusion with noise

- Recorded runtime: Python 3.10.8, PyTorch 2.0.1+cu117, CUDA 11.7, NumPy 1.24.1, SciPy 1.14.1, scikit-image 0.24.0 and Numba 0.60.0.
- Environment: [original_environment.txt](Case03_SquareNoise/config/original_environment.txt). This is a record of the original installation; local wheel paths must be replaced with equivalent accessible CUDA-compatible packages rather than passed directly to pip.
- Entry point: [replay_first_hit.py](Case03_SquareNoise/code/replay_first_hit.py).
- Inputs: for a condition in [cases.json](Case03_SquareNoise/config/cases.json), use the [archived condition inputs](Case03_SquareNoise/data/), including `controlled_observations.npz`, `observation_protocol.json` and the recorded noise arrays. The [settings](Case03_SquareNoise/config/rule_and_methods.json) specify the available run configuration.

## 4. Marmousi

- Recorded runtime: PyTorch 2.6.0+cu126, CUDA 12.6, sweep-solver 0.3.7, sweepx 0.4.2, NumPy 1.26.4, SciPy 1.15.3 and Ninja 1.13.2. See [runtime_QVOT.txt](Case04_Marmousi/config/runtime_QVOT.txt).
- The native launcher expects one compatible CUDA device (the original qualified backend is RTX 4090/compute capability 8.9), a matching patched native core and libstdc++ runtime (the default Linux path ends in `libstdc++.so.6.0.30`). A C++ compiler is used when the selected native path requires a compiled helper. New nodes require backend qualification; see [training_portability.json](Case04_Marmousi/config/training_portability.json).
- Entry point: [replay.py](Case04_Marmousi/code/replay.py); [prepare_gpu_replay.py](Case04_Marmousi/code/prepare_gpu_replay.py) stages the native runtime.
- Download the [original Marmousi observations and acquisition inputs](https://github.com/Sunjian-Math/QVOT-FWI/releases/download/marmousi-inputs-v1/training_only.npz) to `Case04_Marmousi/data/training_only.npz`. The separate [reference model](Case04_Marmousi/data/truth.npy) is used only for post-inversion evaluation. See [data sources and attribution](DATA_SOURCES.md).
- The NPZ is the original input, not a GPU runtime. The historical native replay launcher additionally requires the separately stored `data/R342_Marmousi_Training_Only_Portability.tar.gz` with its matching patched native core and auxiliary runtime files.

## Launching

Run the common launcher from the repository root. The archive should contain the appropriate case directory and its required input files, or place matching inputs in that case directory. Use a new output path outside the repository.

```bash
# Print a launch plan without running the inversion.
python run.py --case layer --method QVOT --out ../layer

# Execute with the corresponding input archive and a valid configuration.
python run.py --case layer --method QVOT --archive /path/to/inputs.zip --out ../layer --execute
```

Available case names: `layer`, `circle`, `square`, `marmousi`. The runtime selects the corresponding implementation. A successful launch-plan check does not execute an inversion; full native execution requires the matching inputs and GPU environment.

The mechanism tests have dedicated [graph](Mechanism_Experiments/graph_geometry/requirements.txt) and [waveform](Mechanism_Experiments/waveform_geometry/requirements.txt) CPU dependencies. Data attribution and software license information are in [DATA_SOURCES.md](DATA_SOURCES.md).
