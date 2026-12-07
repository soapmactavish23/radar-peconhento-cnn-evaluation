import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_results import compare_pair, metrics, read_json, run, ROOT


class ComparatorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.protocol = read_json(ROOT / "protocol.json")
        self.protocol["models"] = {"ResNet50": {"shape": [1, 2, 2, 3], "tensor_atol": 0.00002}}
        self.protocol["repetitions"] = 1
        self.entry = {"id": "sample", "sha256": "a" * 64, "format": "PNG", "mode": "RGB"}
        self.python = self.root / "python"
        self.flutter = self.root / "flutter"

    def export(self, root, rgb=0, scores=(1, 0, 0, 0), tensor=0):
        rep = root / "sample/repetition_01"
        folder = rep / "ResNet50"
        folder.mkdir(parents=True, exist_ok=True)
        records = {}
        for stage, data in {
            "oriented_rgb": np.full((2, 2, 3), rgb, dtype="u1"),
            "resized_rgb": np.full((2, 2, 3), rgb, dtype="u1"),
            "input_tensor": np.full((1, 2, 2, 3), tensor, dtype="<f4"),
            "output_scores": np.array(scores, dtype="<f4"),
        }.items():
            raw = data.tobytes()
            ((rep if stage == "oriented_rgb" else folder) / (stage + ".bin")).write_bytes(raw)
            records[stage] = {"shape": list(data.shape), "dtype": str(data.dtype),
                              "byte_order": "little", "sha256": hashlib.sha256(raw).hexdigest()}
        index = int(np.argmax(scores))
        meta = {"status": "ok", "image_id": "sample", "repetition": 1, "model_name": "ResNet50",
                "image_sha256": self.entry["sha256"], "model_sha256": "b" * 64,
                "labels": self.protocol["labels"], "input_shape": [1, 2, 2, 3], "output_shape": [1, 4],
                "dtype": "float32", "byte_order": "little", "layout": "NHWC",
                "environment": {"commit": "test"}, "scores": list(scores), "predicted_index": index,
                "predicted_label": self.protocol["labels"][index], "artifacts": records}
        (folder / "metadata.json").write_text(json.dumps(meta))
        (rep / "status.json").write_text('{"status":"ok"}')

    def pair(self):
        return compare_pair(self.python, self.flutter, self.entry, 1, "ResNet50", self.protocol)

    def test_equal(self):
        self.export(self.python)
        self.export(self.flutter)
        self.assertEqual(self.pair()["status"], "pass")

    def test_rgb_mismatch(self):
        self.export(self.python)
        self.export(self.flutter, rgb=1)
        self.assertEqual(self.pair()["status"], "fail")
        self.assertIsNone(self.pair()["tensor_pass"])
        self.entry["format"] = "JPEG"
        self.assertEqual(self.pair()["status"], "investigate")

    def test_tensor_and_argmax(self):
        self.export(self.python)
        self.export(self.flutter, scores=(0, 1, 0, 0), tensor=1)
        row = self.pair()
        self.assertEqual(row["status"], "fail")
        self.assertFalse(row["tensor_pass"])
        self.assertFalse(row["argmax_agreement"])

    def test_missing_and_corruption(self):
        self.export(self.python)
        self.assertEqual(self.pair()["status"], "missing")
        self.export(self.flutter)
        (self.flutter / "sample/repetition_01/ResNet50/output_scores.bin").write_bytes(b"bad")
        self.assertEqual(self.pair()["status"], "invalid")

    def test_report_includes_missing(self):
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"images": [self.entry]}))
        output = self.root / "comparison"
        summary = run(manifest, self.python, self.flutter, output, self.protocol)
        self.assertEqual(summary["expected_pairs"], 1)
        self.assertEqual(summary["counts"], {"missing": 1})
        self.assertFalse(summary["all_pass"])
        self.assertTrue((output / "comparison.csv").exists())

    def test_unsigned_difference(self):
        self.assertEqual(metrics(np.array([0], dtype="u1"), np.array([255], dtype="u1"))["max_abs"], 255)


if __name__ == "__main__":
    unittest.main()
