#!/bin/bash
# Download the model checkpoints of the FunREC pipeline. Run from the repository root.
# Usage: bash download_models.sh
#
# Fetches TAPIP3D and SAM 1. The weights of SAM 3 and RoMaV2 are downloaded automatically on first
# use (SAM 3 needs `hf auth login`).

set -euo pipefail

# --- Output helpers (colours only when writing to a terminal) ---
if [ -t 1 ]; then
    BOLD=$'\033[1m'; BLUE=$'\033[34m'; GREEN=$'\033[32m'
    YELLOW=$'\033[33m'; RED=$'\033[31m'; DIM=$'\033[2m'; RESET=$'\033[0m'
else
    BOLD=; BLUE=; GREEN=; YELLOW=; RED=; DIM=; RESET=
fi

info() { printf '%s    %s%s\n' "$DIM" "$1" "$RESET"; }
warn() { printf '%s[warn] %s%s\n' "$YELLOW" "$1" "$RESET" >&2; }
die()  { printf '%s[error] %s%s\n' "$RED" "$1" "$RESET" >&2; exit 1; }

TOTAL=2
STEP=0
DOWNLOADED=0
SKIPPED=0

# fetch <name> <destination> <url> <approx size>
fetch() {
    local name="$1" dest="$2" url="$3" size="$4"
    STEP=$((STEP + 1))
    printf '\n%s==> [%d/%d] %s%s\n' "$BOLD$BLUE" "$STEP" "$TOTAL" "$name" "$RESET"

    if [ -f "$dest" ]; then
        info "already present at $dest ($(du -h "$dest" | cut -f1)) — skipping"
        SKIPPED=$((SKIPPED + 1))
        return
    fi

    info "destination: $dest"
    info "size:        ~$size"
    mkdir -p "$(dirname "$dest")"
    # Download to a temporary name so an interrupted transfer is never mistaken
    # for a complete checkpoint on the next run.
    if ! wget --progress=bar:force -O "$dest.part" "$url"; then
        rm -f "$dest.part"
        die "Download failed: $name. Check the network connection and run the script again."
    fi
    mv "$dest.part" "$dest"
    info "done ($(du -h "$dest" | cut -f1))"
    DOWNLOADED=$((DOWNLOADED + 1))
}

# --- Pre-flight checks ---
[ -f pyproject.toml ] || die "Run this script from the repository root (no pyproject.toml here)."
command -v wget >/dev/null 2>&1 || die "wget is not installed. Install it, or download the checkpoints by hand (URLs are in this script)."

printf '%s\n' "${BOLD}Downloading FunREC model checkpoints${RESET}"
info "already-downloaded checkpoints are skipped"

fetch "TAPIP3D — 3D point tracking" \
    "third_party/tapip3d/checkpoints/tapip3d_final.pth" \
    "https://huggingface.co/zbww/tapip3d/resolve/main/tapip3d_final.pth" \
    "300 MB"

fetch "SAM 1 ViT-H — keyframe oversegmentation" \
    "third_party/sam/checkpoints/sam_vit_h_4b8939.pth" \
    "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth" \
    "2.4 GB"

# --- Summary ---
printf '\n%s✓ Checkpoints ready (%d downloaded, %d already present)%s\n' \
    "$BOLD$GREEN" "$DOWNLOADED" "$SKIPPED" "$RESET"

if command -v hf >/dev/null 2>&1 && HF_USER=$(hf auth whoami 2>/dev/null) && [ -n "$HF_USER" ]; then
    info "Hugging Face: logged in ($HF_USER) — SAM 3 weights download on first use."
    info "An error 401 in that download means that access to facebook/sam3 has not been granted yet."
else
    printf '\n%sSAM 3 weights are gated and still need authentication:%s\n' "$BOLD" "$RESET"
    printf '  1. Request access at %shttps://huggingface.co/facebook/sam3%s\n' "$BLUE" "$RESET"
    printf '  2. Once approved, run: %shf auth login%s\n' "$BOLD" "$RESET"
fi
printf '%s\nRoMaV2 weights download automatically on first use — nothing to do.%s\n' "$DIM" "$RESET"
