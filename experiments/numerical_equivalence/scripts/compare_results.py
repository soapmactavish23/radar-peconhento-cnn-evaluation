"""Compare exported full-pipeline artifacts against the prespecified protocol."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("oriented_rgb", "resized_rgb", "input_tensor", "output_scores")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_result(root, entry, repetition, model, protocol):
    folder = root / entry["id"] / f"repetition_{repetition:02d}"
    require(read_json(folder / "status.json")["status"] == "ok", "Failed repetition")
    meta = read_json(folder / model / "metadata.json")
    shape = protocol["models"][model]["shape"]
    for key, expected in {
        "status": "ok", "image_id": entry["id"], "repetition": repetition,
        "model_name": model, "image_sha256": entry["sha256"],
        "labels": protocol["labels"], "input_shape": shape,
        "output_shape": protocol["output_shape"], "dtype": protocol["dtype"],
        "byte_order": protocol["byte_order"], "layout": protocol["layout"],
    }.items():
        require(meta[key] == expected, f"Invalid metadata: {key}")
    require(re.fullmatch(r"[0-9a-f]{64}", meta["model_sha256"]), "Invalid model hash")
    require(bool(meta["environment"]["commit"]), "Missing commit")
    arrays = {}
    for stage in STAGES:
        record = meta["artifacts"][stage]
        dims = record["shape"]
        rgb = stage.endswith("rgb")
        expected = {"resized_rgb": shape[1:], "input_tensor": shape,
                    "output_scores": [protocol["output_shape"][1]]}
        if stage == "oriented_rgb":
            require(len(dims) == 3 and dims[-1] == 3 and all(type(x) is int and x > 0 for x in dims),
                    "Invalid oriented RGB shape")
            if "width" in entry and "height" in entry:
                w, h = entry["width"], entry["height"]
                if entry.get("exif_orientation", 1) in (5, 6, 7, 8):
                    w, h = h, w
                require(dims == [h, w, 3], "Unexpected oriented dimensions")
        else:
            require(dims == expected[stage], f"Invalid {stage} shape")
        require(record["dtype"] == ("uint8" if rgb else "float32"), "Invalid artifact dtype")
        require(record["byte_order"] == "little", "Invalid byte order")
        path = (folder if stage == "oriented_rgb" else folder / model) / (stage + ".bin")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == record["sha256"], f"Hash mismatch: {stage}")
        require(len(data) == math.prod(dims) * (1 if rgb else 4), f"Invalid length: {stage}")
        array = np.frombuffer(data, dtype="u1" if rgb else "<f4").reshape(dims)
        require(np.isfinite(array).all(), f"Nonfinite {stage}")
        arrays[stage] = array
    scores = arrays["output_scores"]
    require(np.array_equal(np.asarray(meta["scores"], dtype=np.float32), scores), "Scores metadata mismatch")
    index = int(np.argmax(scores))
    require(meta["predicted_index"] == index and meta["predicted_label"] == protocol["labels"][index],
            "Argmax metadata mismatch")
    return meta, arrays


def metrics(a, b):
    require(a.shape == b.shape, "Different artifact shapes")
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"mae": float(delta.mean()), "max_abs": float(delta.max()),
            "exact_fraction": float(np.mean(delta == 0))}


def compare_pair(python, flutter, entry, repetition, model, protocol):
    row = {"image_id": entry["id"], "repetition": repetition, "model": model,
           "format": entry.get("format", "unknown"), "mode": entry.get("mode", "unknown")}
    results = {}
    errors = []
    for name, root in (("python", python), ("flutter", flutter)):
        try:
            results[name] = load_result(root, entry, repetition, model, protocol)
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            errors.append((name, "missing" if isinstance(exc, FileNotFoundError) else "invalid", str(exc)))
    if errors:
        row.update(status="missing" if all(e[1] == "missing" for e in errors) else "invalid",
                   reason="; ".join(f"{n}: {e}" for n, _, e in errors))
        return row
    pm, pa = results["python"]
    fm, fa = results["flutter"]
    row.update(python_commit=pm["environment"]["commit"], flutter_commit=fm["environment"]["commit"],
               python_model_sha256=pm["model_sha256"], flutter_model_sha256=fm["model_sha256"])
    if pm["model_sha256"] != fm["model_sha256"]:
        return dict(row, status="invalid", reason="Different model binaries")
    try:
        for stage in STAGES:
            for key, value in metrics(pa[stage], fa[stage]).items():
                row[f"{stage}_{key}"] = value
        for stage in ("oriented_rgb", "resized_rgb"):
            row[f"{stage}_pixel_agreement"] = float(np.mean(np.all(pa[stage] == fa[stage], axis=-1)))
    except ValueError as exc:
        return dict(row, status="invalid", reason=str(exc))
    rgb_equal = row["oriented_rgb_max_abs"] == 0 and row["resized_rgb_max_abs"] == 0
    exact_required = protocol["lossless_rgb_exact"] and entry.get("format") == "PNG" and entry.get("mode") == "RGB"
    row["rgb_exact_required"] = exact_required
    row["tensor_atol"] = protocol["models"][model]["tensor_atol"]
    row["tensor_pass"] = row["input_tensor_max_abs"] <= row["tensor_atol"] if rgb_equal else None
    row["output_pass"] = row["output_scores_max_abs"] <= protocol["output_atol"]
    row["argmax_agreement"] = pm["predicted_index"] == fm["predicted_index"]
    row["python_label"] = pm["predicted_label"]
    row["flutter_label"] = fm["predicted_label"]
    reasons = []
    if exact_required and not rgb_equal:
        reasons.append("Lossless RGB mismatch")
    if row["tensor_pass"] is False:
        reasons.append("Tensor tolerance exceeded")
    if not row["output_pass"]:
        reasons.append("Output tolerance exceeded")
    if not row["argmax_agreement"]:
        reasons.append("Argmax mismatch")
    row["status"] = "fail" if reasons else ("investigate" if not rgb_equal else "pass")
    row["reason"] = "; ".join(reasons) or ("RGB differs; tensor criterion not applicable" if not rgb_equal else "")
    return row


def summarize(rows):
    counts = Counter(row["status"] for row in rows)
    comparable = [r for r in rows if "argmax_agreement" in r]
    return {"expected_pairs": len(rows), "counts": dict(counts),
            "comparable_pairs": len(comparable),
            "argmax_agreements": sum(r["argmax_agreement"] for r in comparable),
            "argmax_agreement_comparable": (sum(r["argmax_agreement"] for r in comparable) / len(comparable)
                                            if comparable else None),
            "all_pass": bool(rows) and counts["pass"] == len(rows)}


def run(manifest, python, flutter, output, protocol):
    entries = read_json(manifest)["images"]
    ids = [e["id"] for e in entries]
    require(bool(ids) and len(set(ids)) == len(ids), "Empty or duplicate manifest IDs")
    require(all(re.fullmatch(r"[a-zA-Z0-9_.-]+", i) and i not in (".", "..") for i in ids), "Unsafe ID")
    rows = [compare_pair(python, flutter, entry, repetition, model, protocol)
            for entry in entries for repetition in range(1, protocol["repetitions"] + 1)
            for model in protocol["models"]]
    summary = summarize(rows)
    summary["by_model"] = {m: summarize([r for r in rows if r["model"] == m]) for m in protocol["models"]}
    summary["by_format_mode"] = {f"{fmt}/{mode}": summarize([r for r in rows if (r["format"], r["mode"]) == (fmt, mode)])
                                 for fmt, mode in sorted({(r["format"], r["mode"]) for r in rows})}
    summary["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    summary["protocol"] = protocol
    output.mkdir(parents=True, exist_ok=False)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "python", "flutter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.manifest, args.python, args.flutter, args.output, read_json(ROOT / "protocol.json"))
    print(json.dumps({k: result[k] for k in ("expected_pairs", "counts", "all_pass")}))
    raise SystemExit(0 if result["all_pass"] else 1)
