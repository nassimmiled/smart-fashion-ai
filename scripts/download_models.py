"""Download all required model checkpoints from Hugging Face."""

import os
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).absolute().parents[1]
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OOTD_DIR = PROJECT_ROOT / "OOTDiffusion"


def download_ootd_models():
    print("Downloading OOTDiffusion model weights...")
    ootd_checkpoints = OOTD_DIR / "checkpoints"
    ootd_checkpoints.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id="levihsu/OOTDiffusion",
        local_dir=str(ootd_checkpoints / "ootd"),
        ignore_patterns=["*.md", "*.txt"],
    )
    print("  -> OOTDiffusion weights downloaded.")


def download_clip_model():
    print("Downloading CLIP ViT-L/14 model...")
    clip_dir = OOTD_DIR / "checkpoints" / "clip-vit-large-patch14"
    clip_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id="openai/clip-vit-large-patch14",
        local_dir=str(clip_dir),
    )
    print("  -> CLIP model downloaded.")


def download_humanparsing():
    print("Downloading human parsing model...")
    parsing_dir = OOTD_DIR / "checkpoints" / "humanparsing"
    parsing_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id="levihsu/OOTDiffusion",
        local_dir=str(parsing_dir),
        allow_patterns=["*parsing*", "*humanparsing*"],
    )
    print("  -> Human parsing model downloaded.")


if __name__ == "__main__":
    print(f"Checkpoints directory: {CHECKPOINTS_DIR}")
    print(f"OOTDiffusion directory: {OOTD_DIR}")
    print()

    if not OOTD_DIR.exists():
        print("ERROR: OOTDiffusion not found. Run setup.sh first to clone the repo.")
        sys.exit(1)

    download_ootd_models()
    download_clip_model()
    download_humanparsing()

    print()
    print("All models downloaded successfully!")
