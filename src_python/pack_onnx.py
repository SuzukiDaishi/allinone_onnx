from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import external_data_helper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pack external ONNX data into a single ONNX file."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input ONNX path.")
    parser.add_argument("--output", type=Path, required=True, help="Output ONNX path.")
    parser.add_argument(
        "--delete-external",
        action="store_true",
        help="Delete external .onnx.data files referenced by the input model.",
    )
    return parser.parse_args()


def delete_external_files(model_path: Path, model: onnx.ModelProto) -> None:
    base_dir = model_path.parent
    for tensor in model.graph.initializer:
        if not tensor.external_data:
            continue
        for entry in tensor.external_data:
            if entry.key == "location":
                candidate = base_dir / entry.value
                if candidate.exists():
                    candidate.unlink()


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Input ONNX not found: {args.input}")

    model = onnx.load_model(args.input.as_posix(), load_external_data=True)
    external_data_helper.convert_model_from_external_data(model)
    onnx.save_model(model, args.output.as_posix(), save_as_external_data=False)

    if args.delete_external:
        delete_external_files(args.input, model)

    print(args.output.as_posix())


if __name__ == "__main__":
    main()
