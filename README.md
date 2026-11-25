# DuplexLedger

Code release for the paper *DuplexLedger: Benchmarking Transactional Memory in Full-Duplex Speech Agents*.

This repository contains the reproducible implementation of the dataset construction pipeline, adaptive full-duplex evaluation protocol, scoring and offline metrics, five model adapters, and the ACT-Mem reference implementation. The dataset and method-side records are hosted separately at [dontdef/DuplexLedger](https://huggingface.co/datasets/dontdef/DuplexLedger).

## Scope

- `construction/`: release materialization, schemas, validation, and quality checks.
- `evaluation/`: streaming scheduling, VAD, timing, challenge handling, and scoring.
- `metrics/`: deterministic bilingual offline rescoring.
- `adapters/`: interfaces for MiniCPM-o 4.5, Freeze-Omni, Moshi, Lychee-FD, PersonaPlex-7B-v1, and a mock adapter.
- `runtime/`: the Freeze-Omni runtime patch used by the adapter.
- `ACT-Mem/`: the event controller, transactional ledger, typed retriever, training, calibration, and inference code.
- `configs/`: protocol, model, VAD, metric, and environment specifications.

Model checkpoints, audio data, and third-party model source trees are intentionally excluded. They must be obtained from their original sources under their respective licenses.

## Paper-aligned release

The released corpus contains 1,094 bilingual sessions, 6,564 same-session questions and checks, 8,239 audible or silence events, and 3,304 full-duplex challenges. The paper evaluates MiniCPM-o 4.5, Freeze-Omni, Moshi, Lychee-FD, and PersonaPlex-7B-v1. ACT-Mem adds an 8.92M-parameter memory sidecar to a frozen MiniCPM-o 4.5 backbone and uses the session-disjoint 660/175/40/219 train, validation, calibration, and held-out split.

The paper reports 219 held-out sessions and selects the write threshold `tau_write=0.35` on the 40-session calibration split. The implementation defaults and documentation use this value. The lightweight CPU smoke test validates controller and ledger behavior; it does not replace the full audio evaluation reported in the paper.

## Installation

```bash
python -m pip install -e .
python -m pip install -r ACT-Mem/requirements.txt
```

Download the dataset release into a local directory, for example:

```bash
hf download dontdef/DuplexLedger \
  --repo-type dataset \
  --local-dir /path/to/DuplexLedger-data
export ACTMEM_DATA_ROOT=/path/to/DuplexLedger-data/method_data/ACT-Mem
```

The public dataset release uses CC BY 4.0. The code in this repository is licensed separately under Apache-2.0; third-party models and runtimes retain their original licenses.

## Configuration

For evaluation of the released data, set:

```bash
export DUPLEXLEDGER_ROOT=/path/to/DuplexLedger
export CONDA_ROOT=/path/to/conda
export MODEL_ROOT=/path/to/model-checkpoints
export EXTERNALS_ROOT=/path/to/third-party-repositories
```

Dataset construction additionally requires the optional source trees represented by `CONSTRUCTION_SOURCE_ROOT` and `RELEASE_SOURCE_ROOT`. These source trees are not part of the GitHub release. Evaluation can use the prepared data downloaded from Hugging Face without either variable.

## Validation

The repository includes a dependency-light test runner and an ACT-Mem smoke test:

```bash
python tests/run_unit_tests.py
python ACT-Mem/code/scripts/smoke_test.py
python -m compileall -q construction evaluation adapters metrics runtime ACT-Mem/code
```

The full five-model evaluation requires the corresponding external environments, model checkpoints, servers, and GPU resources. Follow [docs/REPRODUCTION.md](docs/REPRODUCTION.md) only after those dependencies have been installed.

## Citation

If you use DuplexLedger in your research, please cite [our paper](https://arxiv.org/abs/2610.27581).

```bibtex
@misc{li2026duplexledgerbenchmarkingtransactionalmemory,
  title         = {DuplexLedger: Benchmarking Transactional Memory in Full-Duplex Speech Agents},
  author        = {Yuxuan Li and Xiangchen Guan and Kunrong Li and Jin Wang and Kaiwen Luo and Yang Xiao and Yufei Guo and Zhisheng Chen and Liang Lin and Kun Wang},
  year          = {2026},
  eprint        = {2610.27581},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2610.27581}
}
```

## License

Code: Apache-2.0. Dataset: CC BY 4.0 in the Hugging Face repository.
