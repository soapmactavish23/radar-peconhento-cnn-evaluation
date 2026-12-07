# Numerical equivalence protocol (v1)

Compare the actual Flutter and Python TFLite pipelines, not duplicate implementations.
This is a pilot for computational equivalence, not accuracy or clinical validation.

## Generate fixtures

From this directory, using Python 3.11 or a compatible environment:

```sh
python -m pip install -r requirements.txt
python scripts/generate_fixtures.py
```

The generator creates 20 synthetic files (12 PNG and 8 JPEG with EXIF orientations 1–8)
and a SHA-256 manifest. Seed 42; Pillow pinned. Encoded bytes can vary with platform
codec builds; generate once and share the exact files and manifest across environments.
Keep the 20 planned real photographs separate, with provenance and permission.
Do not use the definitive evaluation dataset here.

## Procedure

Use protocol.json as the prespecified contract. Record actual commits, model SHA-256,
image SHA-256, OS, hardware, runtime versions, delegates and threads. The recorded
commits are intended versions, not a claim that the parent repository pins them.
For each image and each model, repeat three times in both environments.
Export oriented RGB and resized RGB as row-major uint8 HWC, normalized input as
little-endian float32 NHWC, and all four unrounded output scores in label order.
Record shapes, class index, repetition and any error. Use the same bytes in both
environments. Keep failed or missing pairs in the report.

## Acceptance

Compare SHA-256, shape, dtype, exact RGB pixel agreement, MAE and maximum absolute
difference. Require exact RGB for lossless RGB fixtures; investigate grayscale,
alpha and JPEG differences separately. For identical RGB inputs, apply the
model-specific absolute tensor tolerances in protocol.json (rtol=0).
Require finite outputs, maximum absolute score difference <= 0.001 and identical
argmax (first index on ties). Report all failures; do not silently relax thresholds.
Compare full pipeline and, separately, identical normalized tensors to isolate runtime
differences. Agreement does not establish correctness of predictions.

Planned total: 40 images x 3 models x 2 environments x 3 repetitions = 720
inferences (360 pairs). Synthetic-only stage: 360 inferences (180 pairs).
No experiment has been executed by adding this infrastructure.
Exporters and full-pipeline comparator are implemented; runtime execution remains pending. Generated files are ignored
by default; archive exact fixtures, manifests and results for reproducibility.

## Compare full-pipeline exports

From this directory:

```sh
python -m unittest discover -s tests -v
python scripts/compare_results.py --manifest manifests/synthetic.json --python results/python/run1 --flutter results/flutter/run1 --output results/comparison/run1
```

Use fresh output directories and the same manifest for both exporters. CSV contains
one row per expected image/model/repetition, including missing and invalid pairs.
JSON summarizes counts and argmax agreement among comparable pairs, separately by
model and format/mode. A nonzero exit means not all pairs passed. RGB differences
outside the lossless RGB PNG requirement are flagged for investigation, not silently
accepted. Tensor tolerance applies only when both RGB stages match exactly.
Model hashes must agree; artifact hashes are verified against metadata. These checks
do not authenticate provenance independently. Actual commit and environment records
must also be reviewed before interpreting results. Shared-input runtime isolation
and within-platform repeatability analysis are separate pending activities.
