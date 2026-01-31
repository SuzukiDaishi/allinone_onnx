from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch
from omegaconf import OmegaConf

from allin1.models.loaders import load_pretrained_model


class AllInOneOnnxWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, spec: torch.Tensor):
        outputs = self.model(spec)
        return (
            outputs.logits_beat,
            outputs.logits_downbeat,
            outputs.logits_section,
            outputs.logits_function,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export allin1 model to ONNX.")
    parser.add_argument(
        "--model",
        default="harmonix-fold0",
        help="Model name (e.g. harmonix-fold0, harmonix-all).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("onnx") / "allinone.onnx",
        help="Output ONNX model path.",
    )
    parser.add_argument(
        "--config-json",
        type=Path,
        default=Path("onnx") / "allinone.json",
        help="Output config JSON path for ONNX inference.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=18,
        help="ONNX opset version.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=500,
        help="Dummy frame length for export.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device for export (cpu or cuda).",
    )
    return parser.parse_args()


def build_config_payload(cfg: Any, model_name: str, frames: int) -> Dict[str, Any]:
    data_cfg = cfg.data
    payload = {
        "model_name": model_name,
        "sample_rate": int(cfg.sample_rate),
        "hop_size": int(cfg.hop_size),
        "fps": int(cfg.fps),
        "window_size": int(cfg.window_size),
        "num_bands": int(cfg.num_bands),
        "fmin": int(cfg.fmin),
        "fmax": int(cfg.fmax),
        "min_hops_per_beat": int(cfg.min_hops_per_beat),
        "threshold_beat": float(cfg.threshold_beat),
        "threshold_downbeat": float(cfg.threshold_downbeat),
        "best_threshold_beat": cfg.best_threshold_beat,
        "best_threshold_downbeat": cfg.best_threshold_downbeat,
        "dim_input": int(cfg.dim_input),
        "data": {
            "num_instruments": int(data_cfg.num_instruments),
            "num_labels": int(data_cfg.num_labels),
        },
        "export_frames": int(frames),
    }
    return payload


def main() -> None:
    args = parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    model = load_pretrained_model(model_name=args.model, device=args.device)
    model.eval()
    if hasattr(model, "models") and isinstance(model.models, list):
        model.models = torch.nn.ModuleList(model.models)
    for param in model.parameters():
        param.requires_grad_(False)

    wrapper = AllInOneOnnxWrapper(model)
    wrapper.eval()

    num_instruments = int(model.cfg.data.num_instruments)
    freq_bins = int(model.cfg.dim_input)
    dummy_input = torch.randn(
        1, num_instruments, args.frames, freq_bins, device=args.device
    )

    output_names = [
        "logits_beat",
        "logits_downbeat",
        "logits_section",
        "logits_function",
    ]
    dynamic_axes = {
        "spec": {0: "batch", 2: "frames"},
        "logits_beat": {0: "batch", 1: "frames"},
        "logits_downbeat": {0: "batch", 1: "frames"},
        "logits_section": {0: "batch", 1: "frames"},
        "logits_function": {0: "batch", 2: "frames"},
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy_input,
            args.output.as_posix(),
            input_names=["spec"],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            export_params=True,
            do_constant_folding=True,
            dynamo=False,
        )

    cfg_payload = build_config_payload(model.cfg, args.model, args.frames)
    args.config_json.parent.mkdir(parents=True, exist_ok=True)
    args.config_json.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    print(f"Wrote ONNX model: {args.output}")
    print(f"Wrote ONNX config: {args.config_json}")


if __name__ == "__main__":
    main()
