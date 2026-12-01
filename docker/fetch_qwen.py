"""Download the Qwen3-0.6B files scripts/export_weights.py reads."""

import os
import sys

from huggingface_hub import hf_hub_download

REPO_ID = "Qwen/Qwen3-0.6B"
WEIGHT_FILES = ("config.json", "model.safetensors", "tokenizer.json")


def destination_dir() -> str:
    if len(sys.argv) > 1:
        return sys.argv[1]
    return os.environ.get("MODEL_DIR", "models/qwen3-0.6b-bf16")


def fetch_weights(model_dir: str) -> None:
    os.makedirs(model_dir, exist_ok=True)
    for filename in WEIGHT_FILES:
        saved = hf_hub_download(
            REPO_ID,
            filename=filename,
            local_dir=model_dir,
        )
        print(saved, flush=True)


def main() -> None:
    fetch_weights(destination_dir())


if __name__ == "__main__":
    main()
