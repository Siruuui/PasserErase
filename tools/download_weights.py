"""Fetch the official checkpoints required by a PasserErase route."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
LOOPSEG = (
    "https://github.com/Siruuui/LoopDVR_Weights/releases/download/v1.0/loopseg-l.pth",
    "97f59c0d6cb6c76e76fa7796e4faaa8f94d41427c18bd7cfff05f8aa9272b680",
)
MATTING = (
    "https://huggingface.co/FudanCVL/SAM2Matting/resolve/"
    "4315db9c60d27fde396b09765748a0ca6c97bed5/checkpoints/SAM2Matting-SAM2.1Tiny.pt",
    "5b9321e3b51bc20f5b84c208746cc083dd3053dd701590f2e88dc8640afcc39d",
)
QWEN = {"Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"}
FLUX = "black-forest-labs/FLUX.2-klein-4B"
FLUX_REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
FLUX_FILES = ["LICENSE.md", "model_index.json", "scheduler/*", "transformer/*", "vae/*",
              "tokenizer/*", "text_encoder/config.json"]


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}")


def download_file(folder, url, checksum):
    target = folder / url.rsplit("/", 1)[1]
    if target.exists():
        verify(target, checksum)
        return
    with TemporaryDirectory(dir=folder) as tmp:
        part = Path(tmp) / target.name
        with urlopen(url, timeout=120) as response, part.open("wb") as stream:
            copyfileobj(response, stream, 1024 * 1024)
        verify(part, checksum)
        part.replace(target)


def main():
    routes = json.loads((ROOT / "configs/routes.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=[*routes, "all"], default="quality")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--list", action="store_true", help="Print sources and destination paths without downloading")
    args = parser.parse_args()
    selected = routes.values() if args.route == "all" else [routes[args.route]]
    models = sorted({route["qwen"] for route in selected})
    snapshots = [(f"Qwen/{name}", QWEN[name], ["*.json", "*.jinja", "*.txt", "*.safetensors", "LICENSE*"])
                 for name in models]
    snapshots.append((FLUX, FLUX_REVISION, FLUX_FILES))
    if not args.list:
        from huggingface_hub import snapshot_download
        args.weights.mkdir(exist_ok=True, parents=True)
    for url, digest in [LOOPSEG, MATTING]:
        print(f"{url} -> {args.weights / url.rsplit('/', 1)[1]}", flush=True)
        if not args.list:
            download_file(args.weights, url, digest)
    for repo, revision, patterns in snapshots:
        target = args.weights / repo.split("/")[1]
        print(f"https://huggingface.co/{repo}/tree/{revision} -> {target}", flush=True)
        if not args.list:
            snapshot_download(repo_id=repo, revision=revision, local_dir=target, allow_patterns=patterns)


if __name__ == "__main__":
    main()
