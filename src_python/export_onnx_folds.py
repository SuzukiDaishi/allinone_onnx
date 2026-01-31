from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export harmonix fold ONNX models.")
    parser.add_argument(
        "--models",
        default="harmonix-fold0,harmonix-fold1,harmonix-fold2,harmonix-fold3,harmonix-fold4,harmonix-fold5,harmonix-fold6,harmonix-fold7",
        help="Comma-separated model names to export.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("onnx") / "folds",
        help="Output directory for ONNX files.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=10240,
        help="Dummy frame length for export.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=18,
        help="ONNX opset version.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device for export (cpu or cuda).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("onnx") / "ensemble_manifest.json",
        help="Manifest JSON output path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        raise SystemExit("No models specified.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    for model in models:
        out_path = args.out_dir / f"{model}.onnx"
        cfg_path = args.out_dir / f"{model}.json"
        cmd = [
            sys.executable,
            "src_python/convert_onnx.py",
            "--model",
            model,
            "--frames",
            str(args.frames),
            "--opset",
            str(args.opset),
            "--device",
            args.device,
            "--output",
            out_path.as_posix(),
            "--config-json",
            cfg_path.as_posix(),
        ]
        print("+", " ".join(cmd))
        subprocess.run(cmd, check=True)
        exported.append((out_path, cfg_path))

    thresholds = []
    for _model_path, cfg_path in exported:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        val = cfg.get("best_threshold_downbeat", None)
        if val is not None:
            thresholds.append(float(val))
    best_threshold_downbeat = (
        sum(thresholds) / len(thresholds) if thresholds else None
    )

    manifest = {
        "models": [p.as_posix() for p, _ in exported],
        "configs": [c.as_posix() for _, c in exported],
        "best_threshold_downbeat": best_threshold_downbeat,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(args.manifest.as_posix())


if __name__ == "__main__":
    main()
