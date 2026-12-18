#!/bin/bash
# Install FunREC. Run from the repository root.
#
# Usage:
#   bash install.sh              # core pipeline only
#   bash install.sh --eval       # + evo and pytorch3d (needed by `python -m toolkit.eval`)
#   bash install.sh --portable   # build SupeRansac for every x86-64 CPU (the default)
#   bash install.sh --native     # build SupeRansac for the CPU of this machine only; it may not run
#                                # on other machines
# Options can be combined.

WITH_EVAL=0
PORTABLE=1
PYTORCH3D_TAG=v0.7.9

while [ $# -gt 0 ]; do
    case "$1" in
        --eval) WITH_EVAL=1 ;;
        --portable) PORTABLE=1 ;;
        --native) PORTABLE=0 ;;
        -h|--help)
            sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            echo "Valid options: --eval, --portable, --native, --help" >&2
            exit 1
            ;;
    esac
    shift
done

# --- Output helpers (colours only when writing to a terminal) ---
if [ -t 1 ]; then
    BOLD=$'\033[1m'; BLUE=$'\033[34m'; GREEN=$'\033[32m'
    YELLOW=$'\033[33m'; RED=$'\033[31m'; DIM=$'\033[2m'; RESET=$'\033[0m'
else
    BOLD=; BLUE=; GREEN=; YELLOW=; RED=; DIM=; RESET=
fi

TOTAL=8
[ "$WITH_EVAL" = "1" ] && TOTAL=$((TOTAL + 2))
STEP=0

step() {  # step "<title>" "<why it matters>"
    STEP=$((STEP + 1))
    printf '\n%s==> [%d/%d] %s%s\n' "$BOLD$BLUE" "$STEP" "$TOTAL" "$1" "$RESET"
    [ -n "$2" ] && printf '%s    %s%s\n' "$DIM" "$2" "$RESET"
}
info() { printf '%s    %s%s\n' "$DIM" "$1" "$RESET"; }
warn() { printf '%s[warn] %s%s\n' "$YELLOW" "$1" "$RESET" >&2; }
die()  { printf '%s[error] %s%s\n' "$RED" "$1" "$RESET" >&2; exit 1; }

# --- Pre-flight checks ---
[ -f pyproject.toml ] || die "Run this script from the repository root (no pyproject.toml here)."
[ -f third_party/sam3/pyproject.toml ] || \
    die "Submodules are missing. Run: git submodule update --init --recursive"
[ -n "$CONDA_PREFIX" ] || \
    warn "No conda/micromamba environment is active. The Ceres build needs one. Run: micromamba activate funrec"

printf '%s\n' "${BOLD}Installing FunREC${RESET}"
info "environment: ${CONDA_PREFIX:-<none>}"
info "extras:      eval=$( [ "$WITH_EVAL" = 1 ] && echo yes || echo no ), portable=$( [ "$PORTABLE" = 1 ] && echo yes || echo no )"

SECONDS=0

step "Installing uv" "package installer used for everything below"
pip install uv || die "Could not install uv."

export UV_HTTP_TIMEOUT=600
info "UV_HTTP_TIMEOUT=$UV_HTTP_TIMEOUT (raise it if downloads time out)"

step "Installing core dependencies" "PyTorch 2.7.1+cu126, xformers, torch-scatter, ... — the big one"
uv pip install -e . || die "Core dependency install failed."

step "Installing RoMaV2" "dense feature matching for camera poses"
uv pip install -e third_party/romav2 --no-deps || die "RoMaV2 install failed."

step "Installing SupeRansac" "robust rigid-transform fitting for camera and part poses (compiles C++)"
# The portable build (default) compiles SupeRansac without -march=native, so that it runs on every
# x86-64 CPU. Both toolchain files make the build use the environment's Python
# (cmake/superansac_python.cmake).
if [ "$PORTABLE" = "1" ]; then
    info "portable build: -march=native switched off by cmake/superansac_portable.cmake"
    SUPERANSAC_CMAKE="$PWD/cmake/superansac_portable.cmake"
else
    info "native build: runs only on CPUs like this machine's (--native)"
    SUPERANSAC_CMAKE="$PWD/cmake/superansac_python.cmake"
fi
# CMake keeps the compiler flags of the first configure in the build directory.
rm -rf third_party/superansac/build
CMAKE_TOOLCHAIN_FILE="$SUPERANSAC_CMAKE" uv pip install --refresh-package pysuperansac --reinstall-package pysuperansac \
    third_party/superansac/ || die "SupeRansac install failed."

step "Installing SAM 1" "keyframe oversegmentation"
uv pip install -e third_party/sam || die "SAM 1 install failed."

step "Installing SAM 3" "hand / object segmentation and mask propagation"
uv pip install -e "third_party/sam3[dev]" || die "SAM 3 install failed."

step "Building TAPIP3D pointops2" "CUDA extension for 3D point tracking — a few minutes"
info "target architectures: 7.0 7.5 8.0 8.6 8.9 9.0+PTX (V100 through H100)"
cd third_party/tapip3d/third_party/pointops2 || die "pointops2 directory not found."
TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0+PTX" \
    LIBRARY_PATH=$CONDA_PREFIX/lib:$LIBRARY_PATH python setup.py install \
    || die "pointops2 build failed. Check that nvcc matches torch.version.cuda (12.6)."
cd ../../../.. || exit 1

step "Building Ceres pose-graph optimizers" "compiles funrec/_ceres/*.so"
mkdir -p build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
    || die "CMake configure failed."
cmake --build build -j || die "Ceres build failed."

# --- Optional extras (last: pytorch3d takes several minutes to compile) ---

if [ "$WITH_EVAL" = "1" ]; then
    step "Installing eval extras" "evo — trajectory metrics for the camera_pose task"
    uv pip install -e ".[eval]" || die "Eval extras install failed."

    # pytorch3d (Chamfer distance) — not on PyPI, requires special build flags
    step "Building pytorch3d" "Chamfer distance for the reconstruction task — several minutes"
    TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0+PTX" \
        uv pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@$PYTORCH3D_TAG" \
        || die "pytorch3d build failed."
fi

# --- Summary ---
printf '\n%s✓ FunREC installed in %dm %ds%s\n' "$BOLD$GREEN" $((SECONDS / 60)) $((SECONDS % 60)) "$RESET"
printf '\n%sNext steps:%s\n' "$BOLD" "$RESET"
printf '  1. bash download_models.sh      %s# TAPIP3D + SAM 1 checkpoints%s\n' "$DIM" "$RESET"
printf '  2. hf auth login                %s# gated SAM 3 weights (request access first)%s\n' "$DIM" "$RESET"
printf '  3. export GEMINI_API_KEY="..."  %s# used by the articulation_type step%s\n' "$DIM" "$RESET"
if [ "$WITH_EVAL" = "0" ]; then
    printf '\n%sEval extras were not installed. To add them later: bash install.sh --eval%s\n' "$DIM" "$RESET"
fi
printf '\n%sSee INSTALL.md for verification and troubleshooting.%s\n' "$DIM" "$RESET"
