from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import allin1

try:
    import torch
except Exception:
    torch = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run allin1 on an audio file and export a compact analysis json."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to an input audio file (wav/mp3/etc).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory where allin1 will write its outputs.",
    )
    parser.add_argument(
        "--analysis-json",
        type=Path,
        default=None,
        help="Path for the compact analysis json (default: output/analysis.json).",
    )
    parser.add_argument(
        "--result-json",
        type=Path,
        default=None,
        help="Path to allin1 result json if it is not in the output dir.",
    )
    parser.add_argument(
        "--model",
        default="harmonix-all",
        help="Model name (e.g. harmonix-all, harmonix-fold0).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device for inference (cuda or cpu). Defaults to cuda if available.",
    )
    parser.add_argument(
        "--demix-dir",
        type=Path,
        default=Path("demix"),
        help="Directory where Demucs stems are stored.",
    )
    parser.add_argument(
        "--spec-dir",
        type=Path,
        default=Path("spec"),
        help="Directory where spectrograms are stored.",
    )
    parser.add_argument(
        "--keep-byproducts",
        action="store_true",
        help="Keep Demucs stems + spectrograms.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing analysis outputs.",
    )
    parser.add_argument(
        "--no-multiprocess",
        action="store_true",
        help="Disable multiprocessing in allin1.",
    )
    parser.add_argument(
        "--demucs-shifts",
        type=int,
        default=None,
        help="Override demucs --shifts (0 disables random shift).",
    )
    parser.add_argument(
        "--demucs-seed",
        type=int,
        default=None,
        help="Seed for demucs random shifts.",
    )
    parser.add_argument(
        "--demucs-overlap",
        type=float,
        default=None,
        help="Override demucs --overlap value.",
    )
    parser.add_argument(
        "--demix-device",
        default=None,
        help="Demucs device override (cuda or cpu). Defaults to --device.",
    )
    parser.add_argument(
        "--pre-demix",
        action="store_true",
        help="Run Demucs explicitly before allin1.",
    )
    return parser.parse_args()


def to_builtin(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def resolve_result_json(
    output_dir: Path, input_path: Path, explicit: Path | None
) -> Path:
    if explicit:
        return explicit
    candidate = output_dir / f"{input_path.stem}.json"
    if candidate.exists():
        return candidate
    candidates = sorted(output_dir.glob("*.json"))
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        names = ", ".join(p.name for p in candidates)
        raise FileNotFoundError(
            f"Multiple json files found in {output_dir}: {names}. "
            "Pass --result-json to pick one."
        )
    raise FileNotFoundError(
        f"No allin1 json result found in {output_dir}. "
        "Pass --result-json if it is stored elsewhere."
    )


def ensure_ffmpeg_shared_on_path() -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        ffmpeg_dir = Path(ffmpeg_path).parent
        if any(ffmpeg_dir.glob("avcodec-*.dll")):
            return

    local_appdata = os.environ.get("LOCALAPPDATA")
    if not local_appdata:
        return
    packages_dir = Path(local_appdata) / "Microsoft" / "WinGet" / "Packages"
    if not packages_dir.exists():
        return

    for dll in packages_dir.rglob("avcodec-*.dll"):
        bin_dir = dll.parent
        os.environ["PATH"] = f"{bin_dir};{os.environ.get('PATH', '')}"
        return


def default_device() -> str:
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def stems_exist(stems_dir: Path) -> bool:
    return all((stems_dir / f"{stem}.wav").is_file() for stem in ["bass", "drums", "other", "vocals"])


def demix_audio(
    input_path: Path,
    demix_dir: Path,
    device: str,
    demucs_shifts: Optional[int] = None,
    demucs_seed: Optional[int] = None,
    demucs_overlap: Optional[float] = None,
) -> None:
    ensure_ffmpeg_shared_on_path()
    demix_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "src_python/demucs_cli.py",
        "--out",
        demix_dir.as_posix(),
        "--name",
        "htdemucs",
        "--device",
        device,
        input_path.as_posix(),
    ]
    if demucs_shifts is not None:
        cmd += ["--shifts", str(demucs_shifts)]
    if demucs_seed is not None:
        cmd += ["--seed", str(demucs_seed)]
    if demucs_overlap is not None:
        cmd += ["--overlap", str(demucs_overlap)]
    print(f"Running demucs (htdemucs) on {input_path}...")
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    input_path = args.input
    if not input_path.is_file():
        raise SystemExit(f"Input file not found: {input_path}")

    device = args.device or default_device()
    demix_device = args.demix_device or device
    pre_demix = args.pre_demix or any(
        v is not None
        for v in (args.demucs_shifts, args.demucs_seed, args.demucs_overlap)
    )
    keep_byproducts = args.keep_byproducts or pre_demix

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    ensure_ffmpeg_shared_on_path()

    if pre_demix:
        stems_dir = args.demix_dir / "htdemucs" / input_path.stem
        if not stems_exist(stems_dir):
            demix_audio(
                input_path,
                args.demix_dir,
                demix_device,
                demucs_shifts=args.demucs_shifts,
                demucs_seed=args.demucs_seed,
                demucs_overlap=args.demucs_overlap,
            )

    print("Running allin1...")
    try:
        allin1.analyze(
            str(input_path),
            out_dir=str(output_dir),
            model=args.model,
            device=device,
            demix_dir=str(args.demix_dir),
            spec_dir=str(args.spec_dir),
            keep_byproducts=keep_byproducts,
            overwrite=args.overwrite,
            multiprocess=not args.no_multiprocess,
        )
    except Exception as exc:
        raise SystemExit(f"allin1 failed: {exc}") from exc

    result_json = resolve_result_json(output_dir, input_path, args.result_json)
    result = allin1.load_result(result_json)

    result_dict = {
        "path": to_builtin(result.path),
        "bpm": to_builtin(result.bpm),
        "beats": to_builtin(result.beats),
        "downbeats": to_builtin(result.downbeats),
        "beat_positions": to_builtin(result.beat_positions),
        "segments": [
            {
                "start": to_builtin(seg.start),
                "end": to_builtin(seg.end),
                "label": seg.label,
            }
            for seg in result.segments
        ],
    }

    analysis_path = args.analysis_json or (output_dir / "analysis.json")
    analysis_path.parent.mkdir(parents=True, exist_ok=True)
    with analysis_path.open("w", encoding="utf-8") as f:
        json.dump(result_dict, f, indent=2)

    print(f"Wrote analysis: {analysis_path}")


if __name__ == "__main__":
    main()
