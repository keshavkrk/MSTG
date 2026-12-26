# QCO production promotion

Decision: **NO-GO for verified architecture integration** until the modified code passes the regression suite. The owner has selected qco_v1 for production; the code now selects it by default. This decision does not imply that learning quality, CUDA compatibility, memory fit or training readiness have been demonstrated. Full training remains blocked until face crops are corrected and controlled learning pilots succeed.

## Configuration and compatibility

`configs/base.yaml` provides qco_v1 to inherited production, ablation, evaluation, inference and smoke profiles; the STG constructor also defaults to qco_v1. Generator phases share this model configuration. Training and production evaluation reject `local_stats` unless `--allow-legacy-texture` is explicitly supplied; use `--texture local_stats --allow-legacy-texture` for an authorized legacy or experimental run. The pilot's required explicit `--texture` selection remains an experimental path. Inference reads the explicit mode from the checkpoint and strictly loads its weights; a missing or unknown mode is rejected. Parent configuration comparisons and strict state loading reject mismatched modes; resume compares the full configuration. Use a new output directory for QCO. The QCO single phase cannot initialize from another checkpoint, but can resume its own run. No conversion from legacy weights is performed.

The mode is printed before phase training, stored in the checkpoint configuration, TensorBoard text and JSONL architecture event, and included in evaluation metadata. Inference output metadata includes the checkpoint configuration. Legacy checkpoints with explicit local_stats metadata remain loadable for inference. Missing architecture metadata is not guessed.

## Implementation audit

No QCO mathematical operators were changed. Inspection confirms area pooling of the first two levels, 448-to-256 projection at production widths, 128-level global QCO and graph TEM, eight-level ordered horizontal co-occurrence in masked irregular partitions at scales 1, 2, 3 and 6, and local/enhanced/regional fusion followed by 768-to-64 projection. The shared result is passed to all three FGDBs, which resize it internally. The detailed reference differences, equations, shape trace and historical CPU evidence are in `docs/fstmm_implementation.md`. This is an adaptation of the cited statistical texture method, not a proven exact reconstruction of the face paper.

## Verification

The existing mathematical tests were retained. The integration tests were updated to request legacy explicitly and add default profile and legacy-authorization checks; the existing parent and strict cross-mode loading tests remain. Python 3.12 parsed all seven modified Python files successfully in memory. `git diff --check` should be rerun after this report is added.

The attempted `.\.venv\Scripts\python.exe -m pytest -q --tb=short` exited 1 before collection: the environment points to missing `C:\Program Files\Python311\python.exe`. No tests were executed in this session. The suite includes optimizer-update tests; executing those requires separate approval under the current no-optimizer-updates instruction. Historical CPU passes in the design notes predate this promotion and cannot certify these changes.

## GPU qualification

Not run: no usable project Python/CUDA runtime was available. On the RTX A4000 with Python 3.11, matched CUDA torch/torchvision and the documented actual feature weights, use the approved reviewed 256-pixel fixture and fresh output paths. These existing diagnostics perform forward/backward only, no optimizer steps:

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m mstg check --config configs/qco_qualification.yaml --require-a4000
& $py -m scripts.probe_fstmm --device cuda --recursive
& $py -m scripts.recursive_gradients --device cuda --root <approved-raw-root> --data <approved-fixture-data> --out <new-gradient-output>
& $py -m scripts.gradient_report <new-gradient-output>
& $py -m scripts.pose_attribution --device cuda --root <approved-raw-root> --data <approved-fixture-data> --out <new-attribution-output>
```

Replace placeholders with paths. The probe measures standalone branch forward/backward times and five-stage recursion; the recursive diagnostic computes content-only and full-objective gradient contributions for one-, two- and five-stage prefixes. These commands do **not** fully measure independent 1/2/5-stage throughput or both peak allocated and reserved memory for every objective. Those measurements remain unqualified; no throughput or GPU result is claimed. The existing `python -m mstg benchmark --config configs/qco_qualification.yaml --root <approved-raw-root> --steps 3` performs optimizer updates and is deferred pending separate approval. It must not be mistaken for a backward-only probe.

Historical CPU initialization results in `docs/pose_diagnostics.md` show stage-two pose attribution around 100% of the total common gradient projection for QCO; `docs/recursive_qualification.md` reports final-only QCO Y5-to-Y1 gradient ratio about 1.18e-12 in a synthetic initialization. These are individual diagnostic cases, not training outcomes. Losses and weights were unchanged.

## Modified files and diff

`configs/base.yaml`; `mstg/models.py`, `profiles.py`, `training.py`, `inference.py`, `evaluation.py`, `__main__.py`; `tests/test_fstmm_integration.py`; `docs/fstmm_implementation.md`; `GPU_HANDOVER.md`; this report. Use `git diff --stat` plus `git status --short` for the tracked and untracked summary. `git diff --check` passed with line-ending warnings. No datasets or checkpoints were modified.
