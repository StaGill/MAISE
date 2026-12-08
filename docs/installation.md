# Installation

MAISE supports Python 3.11 and 3.12. Use a separate virtual environment.
The commands below use PyTorch 2.8.0, PyG 2.6.1, and the matching `pyg-lib`
sampler. Install the sampler from the wheel index that matches PyTorch.

## Linux CPU

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-geometric==2.6.1
python -m pip install pyg-lib --only-binary=:all: -f https://data.pyg.org/whl/torch-2.8.0+cpu.html
git clone git@github.com:StaGill/MAISE.git
cd MAISE
python -m pip install '.[map,infer,plot]'
```

Access to this repository is required for cloning. If you received a MAISE wheel,
replace the clone/install steps with installation of that wheel and the same
optional dependencies. No credentials should be placed inside a notebook.

## macOS on Apple silicon

Create the environment as above. Install the macOS PyTorch wheel from PyPI:

```bash
python -m pip install torch==2.8.0 torch-geometric==2.6.1
python -m pip install pyg-lib --only-binary=:all: -f https://data.pyg.org/whl/torch-2.8.0+cpu.html
python -m pip install '.[map,infer,plot]'
```

Use `device="cpu"` for mapping and inference on macOS.

## NVIDIA CUDA on Linux

For the CUDA 12.8 PyTorch build, use its matching sampler index:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torch-geometric==2.6.1
python -m pip install pyg-lib --only-binary=:all: -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
python -m pip install '.[map,infer,plot]'
```

Select `device="cuda"` for MAISE-map and pooled WLS. MGWR runs on CPU.
The NVIDIA driver must support the selected CUDA build. For other CUDA versions,
use the corresponding PyTorch and PyG wheel indexes together.

## Verify the installation

```bash
python -c 'import maise; print(maise.__version__)'
python -c 'import torch, torch_geometric, pyg_lib; print(torch.__version__, torch_geometric.__version__)'
```

Run the first tutorial to verify the full mapping path. Merely importing PyG does
not exercise its neighbor sampler.

## Optional components

| Extra | Purpose |
|---|---|
| `map` | Graph-based alignment, preprocessing, and coordinate sampling |
| `infer` | PyTorch implementation of pooled local WLS |
| `plot` | Matplotlib figures |
| `dev` | Tests, wheel builds, and notebook execution |
| `docs` | Sphinx HTML documentation |

MGWR and result read/write use the base dependencies. Windows users can follow
the Linux instructions inside WSL2.

## Build the documentation

```bash
python -m pip install '.[docs]'
python -m sphinx -W -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` locally. The HTML documentation can be shared
with authorized collaborators without enabling a public documentation service.
