from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare PyTorch vs ONNX vs Rust numerics for allinone."
    )
    parser.add_argument("--input", type=Path, default=None, help="Audio path.")
    parser.add_argument("--stems-dir", type=Path, default=None, help="Stems directory.")
    parser.add_argument("--spec-path", type=Path, default=None, help="Spec .npy path.")
    parser.add_argument(
        "--onnx-model",
        type=Path,
        action="append",
        default=None,
        help="Path to ONNX model (repeat for ensemble).",
    )
    parser.add_argument(
        "--config-json",
        type=Path,
        action="append",
        default=None,
        help="Path to ONNX config JSON (repeat for ensemble).",
    )
    parser.add_argument(
        "--demucs-onnx-model",
        type=Path,
        default=Path("onnx") / "htdemucs.onnx",
    )
    parser.add_argument(
        "--onnx-provider",
        choices=["auto", "cpu", "cuda", "tensorrt"],
        default="auto",
        help="ONNX Runtime provider selection for Python ONNX run.",
    )
    parser.add_argument(
        "--demucs-shift",
        type=int,
        default=None,
        help="Fixed Demucs shift offset for deterministic demix.",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=Path("debug_compare"),
        help="Base directory for debug outputs.",
    )
    parser.add_argument(
        "--debug-preproc",
        action="store_true",
        help="Dump and compare detailed preprocessing stages.",
    )
    parser.add_argument(
        "--skip-python",
        action="store_true",
        help="Skip Python ONNX run.",
    )
    parser.add_argument(
        "--skip-rust",
        action="store_true",
        help="Skip Rust run.",
    )
    parser.add_argument(
        "--run-pytorch-model",
        action="store_true",
        help="Run PyTorch model on the same spec and compare logits.",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Override PyTorch model name (default: config json).",
    )
    parser.add_argument(
        "--pytorch-device",
        default="cpu",
        help="Device for PyTorch model comparison (cpu or cuda).",
    )
    parser.add_argument(
        "--python-cmd",
        default="uv run python",
        help="Python command prefix (default: 'uv run python').",
    )
    parser.add_argument(
        "--cargo-args",
        default="",
        help="Extra args for cargo (e.g. '--release').",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Report output path (default: debug_dir/report.txt).",
    )
    parser.add_argument(
        "--fail-max-abs",
        type=float,
        default=None,
        help="Fail if any compared array exceeds this max abs error.",
    )
    parser.add_argument(
        "--fail-max-rel",
        type=float,
        default=None,
        help="Fail if any compared array exceeds this max rel error.",
    )
    return parser.parse_args()


def run_cmd(cmd: List[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def load_npy(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def compare_arrays(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    if a.shape != b.shape:
        return {"shape_mismatch": 1.0}
    diff = a.astype(np.float64) - b.astype(np.float64)
    abs_diff = np.abs(diff)
    max_abs = float(abs_diff.max()) if abs_diff.size else 0.0
    mean_abs = float(abs_diff.mean()) if abs_diff.size else 0.0
    rmse = float(np.sqrt((diff * diff).mean())) if diff.size else 0.0
    denom = float(np.max(np.abs(a))) + 1e-12
    max_rel = max_abs / denom
    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rmse": rmse,
        "max_rel": max_rel,
    }


def compare_dir_pairs(ref_dir: Path, test_dir: Path) -> List[Tuple[str, Dict[str, float]]]:
    ref_files = {p.name: p for p in ref_dir.glob("*.npy")}
    test_files = {p.name: p for p in test_dir.glob("*.npy")}
    common = sorted(set(ref_files) & set(test_files))
    results: List[Tuple[str, Dict[str, float]]] = []
    for name in common:
        ref = load_npy(ref_files[name])
        test = load_npy(test_files[name])
        stats = compare_arrays(ref, test)
        results.append((name, stats))
    return results


def compare_named_pair(
    name: str, ref_path: Path, test_path: Path, results: List[Tuple[str, Dict[str, float]]]
) -> None:
    if not ref_path.is_file() or not test_path.is_file():
        return
    ref = load_npy(ref_path)
    test = load_npy(test_path)
    results.append((name, compare_arrays(ref, test)))


def compare_analysis(path_a: Path, path_b: Path) -> Dict[str, object]:
    if not path_a.is_file() or not path_b.is_file():
        return {"status": "missing"}
    a = json.loads(path_a.read_text(encoding="utf-8"))
    b = json.loads(path_b.read_text(encoding="utf-8"))

    def diff_list(key: str) -> Dict[str, object]:
        la = a.get(key, [])
        lb = b.get(key, [])
        out = {
            "count_a": len(la),
            "count_b": len(lb),
            "count_diff": len(la) - len(lb),
        }
        if la and lb:
            n = min(len(la), len(lb))
            diffs = [abs(float(la[i]) - float(lb[i])) for i in range(n)]
            out["mean_abs"] = float(np.mean(diffs))
            out["max_abs"] = float(np.max(diffs))
        return out

    return {
        "bpm_a": a.get("bpm"),
        "bpm_b": b.get("bpm"),
        "beats": diff_list("beats"),
        "downbeats": diff_list("downbeats"),
        "segments_count_a": len(a.get("segments", [])),
        "segments_count_b": len(b.get("segments", [])),
    }


def run_python_onnx(args: argparse.Namespace, out_dir: Path) -> None:
    cmd = shlex.split(args.python_cmd)
    cmd += [
        "src_python/run_allinone_onnx.py",
        "--output-dir",
        (out_dir / "output").as_posix(),
        "--debug-dir",
        out_dir.as_posix(),
    ]
    if args.onnx_provider:
        cmd += ["--onnx-provider", args.onnx_provider]
    for model in args.onnx_model:
        cmd += ["--onnx-model", model.as_posix()]
    for cfg in args.config_json:
        cmd += ["--config-json", cfg.as_posix()]
    if args.debug_preproc:
        cmd.append("--debug-preproc")
    if args.spec_path is not None:
        cmd += ["--spec-path", args.spec_path.as_posix()]
    elif args.stems_dir is not None:
        cmd += ["--stems-dir", args.stems_dir.as_posix()]
    elif args.input is not None:
        cmd += ["--input", args.input.as_posix()]
        cmd += ["--demucs-onnx-model", args.demucs_onnx_model.as_posix()]
        if args.demucs_shift is not None:
            cmd += ["--demucs-shift", str(args.demucs_shift)]
    else:
        raise SystemExit("Provide --input, --stems-dir, or --spec-path.")
    run_cmd(cmd)


def run_rust(args: argparse.Namespace, out_dir: Path) -> None:
    cargo_args = shlex.split(args.cargo_args)
    cmd = ["cargo", "run"]
    cmd += cargo_args
    cmd += [
        "--",
        "--output-dir",
        (out_dir / "output").as_posix(),
        "--debug-dir",
        out_dir.as_posix(),
    ]
    for model in args.onnx_model:
        cmd += ["--onnx-model", model.as_posix()]
    for cfg in args.config_json:
        cmd += ["--config-json", cfg.as_posix()]
    if args.debug_preproc:
        cmd.append("--debug-preproc")
    if args.spec_path is not None:
        cmd += ["--spec-path", args.spec_path.as_posix()]
    elif args.stems_dir is not None:
        cmd += ["--stems-dir", args.stems_dir.as_posix()]
    elif args.input is not None:
        cmd += ["--input", args.input.as_posix()]
        cmd += ["--demucs-onnx-model", args.demucs_onnx_model.as_posix()]
        if args.demucs_shift is not None:
            cmd += ["--demucs-shift", str(args.demucs_shift)]
    else:
        raise SystemExit("Provide --input, --stems-dir, or --spec-path.")
    run_cmd(cmd)


def run_pytorch_model(
    spec_path: Path,
    config_json: Path,
    output_dir: Path,
    device: str,
    model_name_override: Optional[str],
) -> None:
    try:
        import torch
        from allin1.models.loaders import load_pretrained_model
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"PyTorch/allin1 not available: {exc}") from exc

    cfg = json.loads(config_json.read_text(encoding="utf-8"))
    model_name = model_name_override or cfg.get("model_name")
    if not model_name:
        raise SystemExit("model_name is missing; pass --model-name.")

    output_dir.mkdir(parents=True, exist_ok=True)
    spec = np.load(spec_path).astype(np.float32)
    if spec.ndim != 3:
        raise SystemExit(f"Expected spec with 3 dims, got {spec.shape}")
    spec_t = torch.from_numpy(spec[None, ...]).to(device)

    model = load_pretrained_model(model_name=model_name, device=device)
    model.eval()
    with torch.no_grad():
        outputs = model(spec_t)
    np.save(output_dir / "logits_beat.npy", outputs.logits_beat.cpu().numpy())
    np.save(output_dir / "logits_downbeat.npy", outputs.logits_downbeat.cpu().numpy())
    np.save(output_dir / "logits_section.npy", outputs.logits_section.cpu().numpy())
    np.save(output_dir / "logits_function.npy", outputs.logits_function.cpu().numpy())


def main() -> None:
    args = parse_args()
    if not args.onnx_model:
        args.onnx_model = [Path("onnx") / "harmonix-fold0.onnx"]
    if not args.config_json:
        args.config_json = [Path("onnx") / "harmonix-fold0.json"]
    debug_dir = args.debug_dir
    debug_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report or (debug_dir / "report.txt")

    if args.input is None and args.stems_dir is None and args.spec_path is None:
        sample = Path("samples") / "2_23_AM.mp3"
        if sample.is_file():
            args.input = sample
        else:
            raise SystemExit("Provide --input, --stems-dir, or --spec-path.")

    python_dir = debug_dir / "python_onnx"
    rust_dir = debug_dir / "rust"
    pytorch_dir = debug_dir / "pytorch_model"

    if not args.skip_python:
        python_dir.mkdir(parents=True, exist_ok=True)
        run_python_onnx(args, python_dir)

    if not args.skip_rust:
        rust_dir.mkdir(parents=True, exist_ok=True)
        run_rust(args, rust_dir)

    lines: List[str] = []
    failed = False

    if not args.skip_python and not args.skip_rust:
        lines.append("== Python ONNX vs Rust ==")
        results = compare_dir_pairs(python_dir, rust_dir)
        compare_named_pair(
            "spec",
            python_dir / "spec_py.npy",
            rust_dir / "spec_rust.npy",
            results,
        )
        compare_named_pair(
            "spec_onnx",
            python_dir / "spec_py_onnx.npy",
            rust_dir / "spec_rust_onnx.npy",
            results,
        )
        results.sort(key=lambda item: item[1].get("max_abs", 0.0), reverse=True)
        for name, stats in results:
            if "shape_mismatch" in stats:
                lines.append(f"{name}: shape mismatch")
                continue
            lines.append(
                f"{name}: max_abs={stats['max_abs']:.6g} mean_abs={stats['mean_abs']:.6g} "
                f"rmse={stats['rmse']:.6g} max_rel={stats['max_rel']:.6g}"
            )

        py_analysis = python_dir / "output" / "analysis.json"
        rs_analysis = rust_dir / "output" / "analysis.json"
        analysis_diff = compare_analysis(py_analysis, rs_analysis)
        lines.append("analysis.json:")
        lines.append(json.dumps(analysis_diff, indent=2))

        if args.fail_max_abs is not None or args.fail_max_rel is not None:
            for name, stats in results:
                if "shape_mismatch" in stats:
                    continue
                if args.fail_max_abs is not None and stats["max_abs"] > args.fail_max_abs:
                    lines.append(f"FAIL max_abs {name}: {stats['max_abs']:.6g}")
                    failed = True
                if args.fail_max_rel is not None and stats["max_rel"] > args.fail_max_rel:
                    lines.append(f"FAIL max_rel {name}: {stats['max_rel']:.6g}")
                    failed = True

    if args.run_pytorch_model:
        if not python_dir.exists():
            raise SystemExit("Python ONNX run required for PyTorch model comparison.")
        spec_path = python_dir / "spec_py.npy"
        if not spec_path.is_file():
            raise SystemExit("Missing spec_py.npy; re-run with Python ONNX debug.")
        if len(args.config_json) != 1:
            raise SystemExit(
                "PyTorch model comparison requires a single --config-json."
            )
        run_pytorch_model(
            spec_path,
            args.config_json[0],
            pytorch_dir,
            args.pytorch_device,
            args.model_name,
        )
        lines.append("== PyTorch model vs Python ONNX logits ==")
        results = compare_dir_pairs(pytorch_dir, python_dir)
        results.sort(key=lambda item: item[1].get("max_abs", 0.0), reverse=True)
        for name, stats in results:
            if not name.startswith("logits_"):
                continue
            if "shape_mismatch" in stats:
                lines.append(f"{name}: shape mismatch")
                continue
            lines.append(
                f"{name}: max_abs={stats['max_abs']:.6g} mean_abs={stats['mean_abs']:.6g} "
                f"rmse={stats['rmse']:.6g} max_rel={stats['max_rel']:.6g}"
            )
        if args.fail_max_abs is not None or args.fail_max_rel is not None:
            for name, stats in results:
                if not name.startswith("logits_"):
                    continue
                if "shape_mismatch" in stats:
                    continue
                if args.fail_max_abs is not None and stats["max_abs"] > args.fail_max_abs:
                    lines.append(f"FAIL max_abs {name}: {stats['max_abs']:.6g}")
                    failed = True
                if args.fail_max_rel is not None and stats["max_rel"] > args.fail_max_rel:
                    lines.append(f"FAIL max_rel {name}: {stats['max_rel']:.6g}")
                    failed = True

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(report_path.as_posix())
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
