"""Remove bystanders from one photograph or a batch using one GPU."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    routes = json.loads((ROOT / "configs/routes.json").read_text())
    parser.add_argument("--route", choices=routes, default="quality")
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True, help="Parent directory for per-image results")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    args = parser.parse_args()
    targets = [args.output / path.stem for path in args.input]
    if len(set(targets)) != len(targets):
        parser.error("Input filenames must have distinct stems")
    for path, target in zip(args.input, targets):
        if not path.is_file():
            parser.error(f"Missing input file: {path}")
        if target.exists():
            parser.error(f"Output already exists: {target}")
    os.environ.setdefault("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1")
    from passererase.pipeline import Models, process
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("Inference requires an NVIDIA GPU with native BF16 support")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    with Models(routes[args.route], args.weights.resolve()) as models:
        for path, target in zip(args.input, targets):
            result, decision, people = process(path, models)
            with TemporaryDirectory(dir=args.output) as tmp:
                case = Path(tmp) / "case"
                case.mkdir()
                result.save(case / "result.png")
                roles = {name: getattr(decision, name) for name in ("subjects", "bystanders", "uncertain")}
                roles["instances"] = [{"id": p.id, "box_xyxy": p.box.tolist(), "score": p.confidence} for p in people]
                (case / "roles.json").write_text(json.dumps(roles, indent=2) + "\n")
                case.rename(target)
            print(target / "result.png", flush=True)


if __name__ == "__main__":
    main()
