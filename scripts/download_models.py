"""Download Hugging Face models into the local models/ directory.

Examples:
    python scripts/download_models.py --model-set base
    python scripts/download_models.py --model-set caption-only
    python scripts/download_models.py --model-set advanced
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow running this script from the project root without installing the package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from huggingface_hub import snapshot_download

from src.config import MODEL_SETS, safe_model_dirname


def download_model(model_id: str, models_dir: Path, revision: str = "main") -> Path:
    local_dir = models_dir / safe_model_dirname(model_id)
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nDownloading {model_id}")
    print(f"Target folder: {local_dir}")

    snapshot_download(
        repo_id=model_id,
        revision=revision,
        local_dir=str(local_dir),
        token=os.getenv("HF_TOKEN"),
        ignore_patterns=["*.h5", "*.ot", "*.msgpack", "tf_model*", "flax_model*"],
    )
    return local_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download model snapshots for the project.")
    parser.add_argument(
        "--model-set",
        choices=sorted(MODEL_SETS.keys()),
        default="base",
        help="Which model set to download.",
    )
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Local directory where model folders will be created.",
    )
    parser.add_argument("--revision", default="main", help="Model revision to download.")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Selected model set: {args.model_set}")
    for model_id in MODEL_SETS[args.model_set]:
        download_model(model_id=model_id, models_dir=models_dir, revision=args.revision)

    print("\nDone. You can now run:")
    print("  python app.py")
    print("\nFor offline mode:")
    print("  VLA_LOCAL_ONLY=1 python app.py")


if __name__ == "__main__":
    main()
