# Proposal method — anchored joint spatial-statistical OBB fusion

One active proposal implementation and one model YAML. Four independent, published OBB baselines, seven proposal ablations, seven hyperparameter dimensions. All experiments use real image pairs and annotations. No simulated scores or substitute baseline architectures.

## Contents

- `models/` and `configs/`: packed source of the single proposal; `layout_manager.py restore` materializes original import paths. `ultralytics/cfg/models/etfnet/proposal.yaml` is the sole proposal YAML.
- `paper_research_pipeline.py`: canonical experiment queue, validation-only screening, checkpoint and prediction receipts, common held-out OBB metrics and reports.
- `paper_mmrotate_runner.py`: actual C2Former author code and MMRotate S2A-Net/Oriented R-CNN adapters, isolated from the local detector.
- `PAPER_BASELINE_PROVENANCE.json`: paper DOIs and source locations.
- `MATHEMATICS.md`: objective, mathematical properties, assumptions and limitations.
- `test_research_pipeline.py`: synthetic unit fixtures for algebra/adapter tests, not research results.

## Main comparison

| ID | Published method | Input | Source |
|---|---|---|---|
| mr_sjpa_proposal | Proposal method | RGB–IR | Local |
| etfnet_official_paper | ETFNet | RGB–IR | Authors |
| c2former_obb | C2Former | RGB–IR | Authors |
| s2anet_rgb | S2A-Net | RGB | MMRotate v0.3.4 |
| oriented_rcnn_rgb | Oriented R-CNN | RGB | MMRotate v0.3.4 |

The two RGB-only models are published OBB detector references, **not** multimodal fusion baselines. Direct concat is deliberately only an architectural ablation. The source is downloaded at execution; ETFNet/C2Former commit SHAs can be pinned with `--etfnet-sha`, `--c2former-sha`. The runner fails if an actual model or dataset is unavailable. No pretrained weights are downloaded for the three MMRotate jobs by default; all detectors train from scratch. C2Former uses batch 1 for memory; the other methods default to batch 4. Preserve original model-specific optimizers and NMS; same maximum detections/score floor and common AP evaluator. YOLO selects best validation checkpoint; MMRotate uses the final epoch fixed in advance. Therefore do not describe this as identical training recipes or claim reproduction of original paper scores.

## Experiment schedule

Three datasets: VEDAI, DroneVehicle and M3FD. M3FD labels are HBB converted to axis-aligned polygons; report separately. VEDAI is RGB–NIR, not thermal IR. Source test splits preserved when available. Otherwise reserve deterministic part of source train. Scene-level independence has not been certified. User must review/accept dataset terms before auto-download.

| Stage | Per dataset | Across 3 datasets |
|---|---:|---:|
| Screening: default + two changes for each of seven hyperparameters, seed 0, 30 epochs | 15 | 45 |
| Main: five methods × three seeds × 100 epochs | 15 | 45 |
| Ablation: seven removals × three seeds × 100 epochs | 21 | 63 |
| Total | 51 | 153 |

Ablations: no spatial search, no canonical rotation (spatial only), no reliability gate, no trust projection, IR residual only, raw concatenation, no identity anchor. The full proposal's three main runs are reused in the ablation table. Hyperparameters: trust radius, gate threshold, groups, statistical grid, shift penalty, shift acceptance margin, identity-anchor margin. One-factor-at-a-time screening; winner is the single best validation configuration, not the independent best level of every hyperparameter. No test data enters screening. Optional robustness stage: 22 conditions × five methods × three seeds × three datasets = 990 measurements including 45 clean measurements reused from main (945 new tests).

## Local commands

```bash
python layout_manager.py check
python layout_manager.py restore
python -m pip install -e .
python -m pip install -r requirements-data.txt
python -m pip install pytest
python -m pytest -q test_research_pipeline.py
python paper_research_pipeline.py --work ./work --stage plan
```

Run the sweep alone before legacy GPU setup, if desired:

```bash
python paper_research_pipeline.py --work ./work --stage sweep --accept-license
```

Prepare compatible MMRotate 0.3.x CUDA environment(s) with upstream dependencies. `setup_mmrotate_env.sh` is an optional Linux bootstrap candidate; not verified on Kaggle. Set path(s) to actual Python executables. If one shared environment works with both forks, use the same interpreter. They run in isolated checkout/import paths. C2Former retains its actual attention and detector implementation and can require considerable GPU memory.

```bash
python paper_research_pipeline.py --work ./work --stage all --accept-license \
  --c2former-python /path/to/legacy/bin/python \
  --mmrotate-python /path/to/legacy/bin/python \
  --max-new-training-jobs 8
```

Repeat the same command/settings with the same work directory to resume. `--stage report` never launches training. `--stage robustness` is separate and uses completed checkpoints. Results and receipts: `work/research`; combined CSV, LaTeX tables, and figures: `work/Final_Paper_Results.zip` after successful completion. Source and dataset caches: `work/upstream`, `work/ETFNet_official_author`, `work/datasets`. Do not move existing work paths without adjusting receipts (they contain absolute paths).

## Kaggle

Upload `Ty_Linh_Final_Research.zip` as a dataset, enable Internet/GPU and copy `Kaggle_Run_Final.py` into a cell (or execute it from the input archive). After reviewing dataset licenses, set `ACCEPT_DATASET_LICENSES=1` to permit downloads. Set `C2FORMER_PYTHON`, `MMROTATE_PYTHON` environment variables for the legacy interpreter. Set `RESEARCH_STAGE=sweep` to start proposal screening alone. Set `PREVIOUS_RESEARCH_DATASET_DIR` to saved Kaggle output to resume; preserve research, upstream checkouts and dataset cache when practical. The runner stops new subprocess work at a 12-hour wall-clock cap; termination may lose the current unfinished epoch. It is not a promise that 153 runs fit one session. See `Kaggle_Run_Final.py` for options. No dummy predictions, no automatic fallback model.

## Validation scope

Local CPU property tests and proposal model forward verified in the delivery environment. External Git clones, full dataset downloads, actual CUDA training, MMRotate build, and end-to-end publication scores were not verified; outbound Git access and CUDA were unavailable. Do not use any synthetic unit fixture as benchmark data. Three paired seeds are descriptive, not sufficient for a strong exact significance claim (minimum two-sided sign-flip p = 0.25). The mathematical identities are preliminary analytical contributions and not a claim of previously unknown classical matrix results.
