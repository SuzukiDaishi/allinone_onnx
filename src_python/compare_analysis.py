from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare analysis.json outputs.")
    parser.add_argument("--a", type=Path, required=True, help="Analysis A")
    parser.add_argument("--b", type=Path, required=True, help="Analysis B")
    parser.add_argument("--c", type=Path, default=None, help="Optional Analysis C")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("documents") / "analysis_compare.json",
        help="Output JSON path.",
    )
    return parser.parse_args()


def diff_list(a: List[float], b: List[float]) -> Dict[str, float]:
    out: Dict[str, float] = {
        "count_a": len(a),
        "count_b": len(b),
        "count_diff": len(a) - len(b),
    }
    if a and b:
        n = min(len(a), len(b))
        diffs = [abs(float(a[i]) - float(b[i])) for i in range(n)]
        out["mean_abs"] = float(np.mean(diffs))
        out["max_abs"] = float(np.max(diffs))
    return out


def segment_boundaries(segments: List[dict]) -> Tuple[List[float], List[str]]:
    starts = [float(seg.get("start", 0.0)) for seg in segments]
    labels = [str(seg.get("label", "")) for seg in segments]
    return starts, labels


def compare_pair(name: str, a: dict, b: dict) -> Dict[str, object]:
    seg_a = a.get("segments", [])
    seg_b = b.get("segments", [])
    starts_a, labels_a = segment_boundaries(seg_a)
    starts_b, labels_b = segment_boundaries(seg_b)
    label_match = 0
    n = min(len(labels_a), len(labels_b))
    for i in range(n):
        if labels_a[i] == labels_b[i]:
            label_match += 1
    return {
        "pair": name,
        "bpm_a": a.get("bpm"),
        "bpm_b": b.get("bpm"),
        "beats": diff_list(a.get("beats", []), b.get("beats", [])),
        "downbeats": diff_list(a.get("downbeats", []), b.get("downbeats", [])),
        "segments_count_a": len(seg_a),
        "segments_count_b": len(seg_b),
        "segment_starts": diff_list(starts_a, starts_b),
        "segment_label_match": {
            "matched": label_match,
            "compared": n,
        },
    }


def main() -> None:
    args = parse_args()
    a = json.loads(args.a.read_text(encoding="utf-8"))
    b = json.loads(args.b.read_text(encoding="utf-8"))
    out: Dict[str, object] = {}
    out["a_vs_b"] = compare_pair("a_vs_b", a, b)

    if args.c is not None:
        c = json.loads(args.c.read_text(encoding="utf-8"))
        out["a_vs_c"] = compare_pair("a_vs_c", a, c)
        out["b_vs_c"] = compare_pair("b_vs_c", b, c)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(args.out_json.as_posix())


if __name__ == "__main__":
    main()
