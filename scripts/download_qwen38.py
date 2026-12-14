"""Run python3 scripts/download_qwen38.py to download or resume in ~/models."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import subprocess
from urllib.parse import quote


MODEL = "Qwen3.8-Flash-Next"
ROOT = Path.home() / "models" / MODEL
HOST = "https://huggingface.co"
CURL = ["curl", "-fsSL", "--connect-timeout", "30", "--speed-limit", "1024",
        "--speed-time", "90", "--retry", "30", "--retry-max-time", "3600"]


def valid(path, entry):
    if not path.exists() or path.stat().st_size != entry["size"]:
        return False
    if "lfs" in entry:
        digest = hashlib.sha256()
        expected = entry["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(f"blob {entry['size']}\0".encode())
        expected = entry["blobId"]
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def download(entry, revision, headers):
    name = entry["rfilename"]
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(name)
    dest = ROOT / name
    if valid(dest, entry):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = f"{HOST}/Qwen/{MODEL}/resolve/{revision}/{quote(name)}"
    for _ in range(3):
        if valid(part, entry):
            break
        if part.exists() and part.stat().st_size >= entry["size"]:
            print("Invalid partial file, restarting", name)
            part.unlink()
        print("Downloading", name, "from byte", part.stat().st_size if part.exists() else 0)
        result = subprocess.run(CURL + ["-H", "@-", "-C", "-", "-o", str(part), url],
                                input=headers)
        if result.returncode and result.returncode not in (6, 7, 18, 28, 56, 92):
            result.check_returncode()
        if valid(part, entry):
            break
        if part.exists() and part.stat().st_size >= entry["size"]:
            print("Checksum mismatch, restarting", name)
            part.unlink()
    else:
        raise RuntimeError(f"Failed to download {name}; rerun to resume")
    part.replace(dest)


if __name__ == "__main__":
    token = (ROOT.parent / ".hf_token").read_text().strip()
    if not token or any(c.isspace() for c in token):
        raise ValueError("Invalid Hugging Face token file")
    headers = f"Authorization: Bearer {token}\n".encode()
    api = f"{HOST}/api/models/Qwen/{MODEL}?blobs=true"
    snapshot = json.loads(subprocess.check_output(CURL + ["-H", "@-", api], input=headers))
    print("Revision", snapshot["sha"])
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(partial(download, revision=snapshot["sha"], headers=headers),
                      snapshot["siblings"]))
    print("Verified", len(snapshot["siblings"]), "files in", ROOT)
