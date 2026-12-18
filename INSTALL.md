# Installation

Setting up FunREC takes five steps: create the environment, install the packages, download
the checkpoints, authenticate for the gated ones, and verify. 

**Run every command from the repository root, with the environment activated.**

### Prerequisites

| | |
|---|---|
| GPU | NVIDIA with bfloat16 support (Ampere or newer, up to H100), at least 24 GB; see [hardware](docs/USAGE.md#before-you-start) |
| CUDA | 12.6 — shipped by `environment.yml`, or from a system module |
| Compiler | GCC 12 — same, shipped or from a module |
| Python | 3.12 (created by `environment.yml`) |
| Package manager | `micromamba` or `conda` |
| Disk | ~25 GB for the environment, submodules and checkpoints |

### TL;DR

```bash
git clone --recursive https://github.com/functionalscenes/FunREC.git
cd FunREC
micromamba env create -f environment.yml -y   # or: conda env create -f environment.yml
micromamba activate funrec
bash install.sh                               # add --eval if you also need the evaluator
bash download_models.sh                       # TAPIP3D + SAM 1 checkpoints
hf auth login                                 # required for the gated SAM 3 weights
export GEMINI_API_KEY="your_key"              # only the articulation_type step needs this
```

The rest of this file explains each step and how to fix things when they break.

---

## 1. Clone the repository

```bash
git clone --recursive https://github.com/functionalscenes/FunREC.git
cd FunREC
```

Already cloned without `--recursive`? Pull the submodules in after the fact:

```bash
git submodule update --init --recursive
```

`third_party/` should then contain five submodules — `romav2`, `superansac`, `tapip3d`,
`sam` and `sam3`. If any are empty directories, the command above did not run.

## 2. Create the environment

`environment.yml` covers everything pip cannot: compilers, CMake, Eigen, Ceres Solver,
OpenCV, pybind11 and the CUDA toolkit.

```bash
micromamba env create -f environment.yml -y
micromamba activate funrec
```

`conda env create -f environment.yml` works identically, just slower.

The environment ships GCC 12 and CUDA 12.6 itself, so it is self-contained.

PyTorch is deliberately **not** in `environment.yml`. It is installed from pip in the next
step, which is what SAM 3 requires.

## 3. Install the Python packages

```bash
bash install.sh
```

One script, six installs and one build:

| Step | What it gives you |
|---|---|
| `uv pip install -e .` | PyTorch 2.7.1 (cu126), xformers, torch-scatter and every other dependency in `pyproject.toml` |
| `third_party/romav2` | RoMaV2 — dense feature matching for camera poses |
| `third_party/superansac` | SupeRansac — robust rigid-transform fitting for part poses |
| `third_party/sam` | SAM 1 — keyframe oversegmentation |
| `third_party/sam3` | SAM 3 — hand / object segmentation and mask propagation |
| `pointops2` (in `third_party/tapip3d`) | CUDA extension for TAPIP3D, compiled for archs 7.0–9.0 |
| `cmake --build build` | Ceres pose-graph optimizers → `funrec/_ceres/*.so` |

The CUDA-specific package indexes (`download.pytorch.org/whl/cu126` and
`data.pyg.org/whl/torch-2.7.1+cu126`) are declared in `pyproject.toml` under `[tool.uv]`,
so you never pass `--index-url` by hand.

### Optional extras

Add a flag to install optional packages on top of the core install:

```bash
bash install.sh --eval   # + evo and pytorch3d, to run `python -m toolkit.eval`
```

`--eval` is the one you want if you plan to evaluate predictions:

- **evo** — trajectory metrics for the `camera_pose` task
- **pytorch3d** — Chamfer distance for the `reconstruction` task. Not on PyPI, so it is
  built from source with `--no-build-isolation`; expect several minutes.

Without them `python -m toolkit.eval` fails at import for those two tasks. The other tasks
(`segmentation`, `articulation`, `part_pose`) work with the core install alone.

The flags are additive and safe to re-run: `install.sh --eval` on an existing install just
adds what is missing.

## 4. Download the model checkpoints

```bash
bash download_models.sh
```

Fetches the two checkpoints that are served as plain files, skipping any already on disk:

- TAPIP3D → `third_party/tapip3d/checkpoints/tapip3d_final.pth`
- SAM 1 ViT-H → `third_party/sam/checkpoints/sam_vit_h_4b8939.pth`

**SAM 3** and **RoMaV2** weights are pulled from Hugging Face on first use instead. RoMaV2
needs nothing from you, but SAM 3 is gated: request access at
[huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3), wait for approval,
then authenticate with a token:

```bash
hf auth login
```

Skipping this makes `hand_segmentation`, `object_segmentation` and `part_segmentation` fail
on their first model build. On a cluster, note that the first run needs outbound network
access from the compute node.

## 5. Set the Gemini API key

One step out of ten — `articulation_type` — asks Gemini whether the moving part is revolute
or prismatic, and for a short label of that part ("drawer", "cabinet door"), which SAM 3 is
then prompted with. Nothing else in the pipeline calls an external API.

Get a key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey), then make it
permanent:

```bash
echo 'export GEMINI_API_KEY="your_key"' >> ~/.bashrc
source ~/.bashrc
```

Use `~/.zshrc` on zsh. A bare `export GEMINI_API_KEY=...` also works, but only for the
lifetime of that shell — the pipeline will stop finding it in the next terminal.

The pipeline reads the key from this variable only. The configs have no key field, so a key
never reaches version control. When Gemini is to be asked and the variable is not set,
`run_system.py` stops before the first step, with an error that says so.

**You can run without Gemini.** The step writes `{output_dir}/articulation_type/result.json`,
and `object_segmentation`, `moving_tracks` and `part_pose` read the object label and the
articulation type from that file, so the step itself has to run. It does not have to call
Gemini: with the source set to `annotation` it writes the ground-truth articulation type of the
dataset and a part noun taken from the interaction description, and needs no key.

```bash
python scripts/run_system.py --config configs/config_real.yaml ... \
  --articulation_source annotation
```

The config key is `model.articulation_type.source`. This is meant for development runs, to save time and API
calls: the articulation type is then the ground truth, so report such results as using the
ground-truth type. `result.json` records which source wrote it.

Without a key and with the source left at `gemini`, `articulation_type` raises and the run
stops there.

## 6. Verify

```bash
python -c "
import torch, romav2, pysuperansac
from funrec._ceres import part_pgo
print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())
print('ceres:', [n for n in dir(part_pgo) if n.endswith('Optimizer')])
"
```

Expected:

```
torch 2.7.1+cu126 | cuda available: True
ceres: ['PrismaticPoseGraphOptimizer', 'RevolutePoseGraphOptimizer']
```

That covers the pip packages, the compiled SupeRansac bindings and the Ceres build. Then
run a single step end to end to confirm the data path and the model downloads:

```bash
python scripts/run_system.py \
  --config configs/config_real.yaml \
  --dataset_path /path/to/RealFun4D \
  --scene_id <scene_id> \
  --interaction_id 1 \
  --steps camera_pose
```

Dropping `--steps` runs all ten steps in order. See `README.md` for the full pipeline.

## 7. Rebuilding and cleaning

After editing C++ sources under `funrec/_ceres/`, or pulling changes to them:

```bash
cmake --build build -j
```

`git pull` updates the sources but not the compiled extension. When the two no longer match,
the `part_pose` step stops with an error that names this command.

To start from a clean slate:

```bash
rm -rf build dist .eggs *.egg-info
```

---

## Troubleshooting

**`ImportError: libstdc++.so.6: version 'CXXABI_1.3.15' not found`**

A system `libstdc++` is shadowing the environment's. Put the environment first on the
library path:

```bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

**`pointops2` fails to compile**

`nvcc` must match the CUDA that PyTorch was built against. Compare:

```bash
nvcc --version
python -c "import torch; print(torch.version.cuda)"   # expect 12.6
```

If they differ, a system CUDA module is shadowing the environment's toolkit — unload it or
fix the order of `PATH`.

**Downloads time out**

`install.sh` sets `UV_HTTP_TIMEOUT=600`. On a slow link, raise it and re-run:

```bash
export UV_HTTP_TIMEOUT=1800
```

**SAM 3 fails with a 401 or "gated repo"**

Access was not granted, or you are not authenticated. Re-check the approval on the
model page, then `hf auth login`.

**SAM 1 raises a bfloat16 error**

`TypeError: Got unsupported ScalarType BFloat16` means SAM 1's mask generator ran inside a
bfloat16 autocast context; SAM 3 opens one when it is built and does not close it. The
pipeline is not affected: the `oversegmentation` step switches autocast off around SAM 1. If you
call `SamAutomaticMaskGenerator` from your own code after building a SAM 3 model in the same
process, do the same:

```python
with torch.autocast("cuda", enabled=False):
    masks = mask_generator.generate(image)
```
