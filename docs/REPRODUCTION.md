# Reproduction

The commands below assume that the repository is available as `DUPLEXLEDGER_ROOT` and that the prepared dataset has been downloaded from `dontdef/DuplexLedger` into `$DUPLEXLEDGER_ROOT/data` or another directory passed explicitly to the command.

## Core checks

```bash
cd "$DUPLEXLEDGER_ROOT"
python tests/run_unit_tests.py
python ACT-Mem/code/scripts/smoke_test.py
```

## Dataset validation

To validate a prepared release:

```bash
python construction/scripts/validate_release.py \
  --data-root "$DUPLEXLEDGER_ROOT/data"
```

To rebuild derived manifests from the optional source trees:

```bash
export CONSTRUCTION_SOURCE_ROOT=/path/to/construction-sources
export RELEASE_SOURCE_ROOT=/path/to/release-sources
bash "$DUPLEXLEDGER_ROOT/scripts/build_dataset.sh"
bash "$DUPLEXLEDGER_ROOT/scripts/validate_release.sh"
```

## Calibration and evaluation

Use only the fixed 40-session calibration split to freeze VAD, trigger, timeout, normalization, and scoring parameters. Keep development and held-out evaluation separate.

Run a mock sample without external models:

```bash
python evaluation/scripts/run_evaluation.py \
  --model mock \
  --sample-id <sample-id> \
  --output-root "$DUPLEXLEDGER_ROOT/outputs/mock"
```

For a native model, start its externally installed server and run the corresponding wrapper, for example:

```bash
bash "$DUPLEXLEDGER_ROOT/scripts/run_moshi_evaluation.sh" \
  --sample-id <sample-id> \
  --output-root "$DUPLEXLEDGER_ROOT/outputs/moshi"
```

Aggregate per-sample results with:

```bash
python evaluation/scripts/evaluate_results.py \
  --manifest "$DUPLEXLEDGER_ROOT/data/manifest.json" \
  --predictions "$DUPLEXLEDGER_ROOT/outputs/moshi" \
  --output "$DUPLEXLEDGER_ROOT/outputs/moshi/metrics.json"
```

The external model repositories, checkpoints, ASR model, and GPU runtime are not redistributed here. Their installation and licenses must be followed independently.
