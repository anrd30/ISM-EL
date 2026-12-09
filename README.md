# When Static Latency Models Fail: Characterizing Cloud RAID-6 Recovery and Controller Performance

[![CI](https://github.com/anrd30/ISM-EL/actions/workflows/ci.yml/badge.svg)](https://github.com/anrd30/ISM-EL/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository is the companion code, hardware harnesses, and raw result data for the IEEE Access paper:

> **When Static Latency Models Fail: Characterizing Cloud RAID-6 Recovery and Controller Performance**
> Aniruddh Shreyas, Aryan Rai, Aakarsh Prabhu, Aditi Rajesh, Rajashree Shettar
> Department of Computer Science and Engineering, RV College of Engineering, Bengaluru, India
> *IEEE Access*, vol. 14, 2026. DOI: `10.1109/ACCESS.2026.DOI` *(to be finalized on publication — see note below)*

> **Abstract.** Storage recovery controllers routinely tune RAID rebuild speeds inside simulators driven by smooth queueing curves or static empirical lookup tables. On public cloud block storage, static rankings break because software RAID token buckets interact with stateful virtualized volumes outside the guest operating system. We re-examine cloud RAID-6 recovery end-to-end across standard SSD, HDD, and non-burstable Premium SSD deployments over two Azure subscriptions, 544 Tencent Cloud workload traces, and dynamic programming reference schedules. Throughput-matched direct-I/O controls show that pure burst timing adds almost zero latency when extra background writes and survivor reads match. Uncapped kernel `md` adaptation drives severe congestion, and persistent slowdowns emerge even with below 2% reported disk burst credits, and the same non-recovering pattern appears on non-burstable Premium SSDs that have no burst-credit bucket at all. Inside fitted-table simulation, feasible latency targets shrink tuning gains beneath table-sampling variance, and forward-in-time validation exposes multi-hour drift. On live cloud clusters the static model's error is bidirectional rather than a single fixed bias: compressed hardware-in-the-loop probes show it underpredicting fixed-rate cost fivefold and inverting controller rankings, while uninterrupted rebuilds on rested disks show the same fitted table overpredicting live latency by roughly 4x. Effective cloud recovery scheduling requires throughput-matched hardware controls and uninterrupted closed-loop evaluation rather than offline table optimization.

**Corresponding author:** Rajashree Shettar (rajashreeshettar@rvce.edu.in)

---

## Table of contents

1. [What's in this repository](#whats-in-this-repository)
2. [Reproducing the paper's results](#reproducing-the-papers-results)
3. [Installation](#installation)
4. [Repository layout](#repository-layout)
5. [Datasets and data availability](#datasets-and-data-availability)
6. [Known limitations](#known-limitations)
7. [License](#license)
8. [Citation](#citation)
9. [Acknowledgments](#acknowledgments)
10. [Project history: the broader experiential-learning project](#project-history-the-broader-experiential-learning-project)

---

## What's in this repository

This repo grew out of a broader RVCE experiential-learning (EL) project on self-healing storage, and it contains more than what made it into the paper. Two things live here side by side:

- **The paper's own evidence (RQ1-RQ3).** Hardware causal-isolation controls on live Azure arrays, the fitted-table dynamic-programming reference and baseline controllers, and the closed-loop hardware-in-the-loop (HIL) and uninterrupted-rebuild validation. This is everything Tables 2-14 and Figures 2-10 of the paper are built from, and it is what the sections below walk you through reproducing.
- **An earlier, broader exploration** of a learned (RL) recovery controller and a fitted failure-hazard model (`agent/`, `hazard/`, `sim/`, `baselines/`, `data_pipeline/`, `contracts/`, `workload/`). This work informed the project's direction but its specific claims (PPO-trained controllers, the XGBoost hazard ensemble, the synthetic simulator) are **not** part of the published paper and should not be cited as such. It's kept here for provenance and because some of its infrastructure (the dynamic-programming solver's underlying cost model, the Backblaze hazard floor used as an external exposure filter in Section IV of the paper) the paper does build on directly. [Project history](#project-history-the-broader-experiential-learning-project) below covers this lane in full detail, including its own decision records and known limitations.

If you arrived here from the paper, you want the next section.

## Reproducing the paper's results

| Paper section | What it claims | Where it lives here |
| --- | --- | --- |
| III-A, III-B: primary SSD/HDD characterization, throughput-matched causal controls, P30 non-burstable replication | Tables 2-5, Figs. 2-4 | `azure_ssd_trace_results/`, `azure_p30_results/`, `paper_figs/gen_fig2_3*.py` |
| III-C: two-subscription / multi-region replication, deployment transfer-cost audit | Table 6-7, Fig. 5 | `azure_hdd_results/`, `paper_figs/` |
| IV: MDP cost model, Backblaze hazard floor, solver verification | Eq. 1-3, Table 8-9, Fig. 6 | `hazard/` (A3/A4 fit and evaluation), `sim/` (DP solver, cost model) |
| V: simulation optimization, baselines, forward cross-validation | Table 10-12, Fig. 7 | `baselines/evaluate.py`, `sim/` |
| VI-A: counterbalanced HIL probe validation | Table 13, Fig. 9 | `azure_realtime_results/calm/`, `azure_realtime_results/storm/` |
| VI-B: uninterrupted 0%->100% continuous rebuilds (calm + disk-storm) | Table 14, Fig. 10 | `azure_realtime_results/`, including the 25-trial P30 storm retest |
| Local-compute extensions (CUSUM changepoint, worst-belief tail objective) | cited in-text, reproducible without cloud access | `_cusum_experiment.py`, `_p99_experiment.py` (run directly, ~2-2.5 min each; see below) |

**What you can rerun locally, no cloud access needed:**

```bash
pip install -r requirements.txt
python _cusum_experiment.py      # writes /tmp/cusum_episodes.csv
python _p99_experiment.py        # prints the tail-penalized vs. static comparison
python -m pytest -q              # full test suite (see Installation below for scope)
```

**What you cannot rerun without live Azure hardware:** everything under `azure_hdd_results/`, `azure_p30_results/`, `azure_ssd_trace_results/`, and `azure_realtime_results/` is the *recorded output* of hardware experiments run against real Azure block storage (two subscriptions, four regions, three storage tiers) — the CSVs and logs in those folders are the primary record. The harness scripts that produced them, and the exact VM/disk provisioning steps, are documented inline in each folder's `.log` files; reproducing the hardware runs themselves requires your own Azure subscription and is not a `pip install && run` exercise. Figure-regeneration scripts in `paper_figs/` read directly from these committed CSVs, so the figures themselves *are* reproducible from what's in the repo.

## Installation

Requires Python 3.11+.

```bash
pip install -r requirements.txt
```

This pulls in `data_pipeline/requirements.txt` and `hazard/requirements.txt` plus `torch` (used only by the `agent/` RL lane — see [Project history](#project-history-the-broader-experiential-learning-project) — and not needed to reproduce anything in the paper itself).

## Repository layout

```
azure_hdd_results/       Raw CSVs + harness logs: primary/replication HDD RAID-6 characterization (Table 6).
azure_p30_results/       Raw CSVs: non-burstable Premium SSD P30 causal-isolation and burn/recovery runs (Tables 4-5).
azure_ssd_trace_results/ Raw CSVs + harness logs: primary SSD RAID-6 characterization (Table 3).
azure_realtime_results/  calm/ and storm/: counterbalanced HIL probes and uninterrupted 0%->100% rebuild trials (Tables 13-14).
paper_figs/              Figure-generation scripts (gen_fig*.py) and their PDF/PNG outputs, reading directly from the azure_*_results/ CSVs.
_cusum_experiment.py     Local-compute, cloud-free: CUSUM changepoint-reset controller vs. the static rule (4 profiles x 20 seeds).
_p99_experiment.py       Local-compute, cloud-free: worst-belief tail-penalized controller vs. the static rule (same protocol).
state_cond_latency_results.csv   State-conditioned latency predictor comparison referenced in Section VI-A.

contracts/          Frozen interface: constants, observation/action shapes, replay-file and disk-index schemas, validators.
sim/                The simulator (QUANTIFY): latency model, episode logic, safety filter, scenario/trace loading, stress scenarios.
                    sim/LIMITATIONS.md is required reading before quoting any simulator number.
hazard/             The risk interface (PREDICT): v0 (constant-rate placeholder) and v1 (fitted 25-model XGBoost
                    bootstrap ensemble with isotonic calibration) used as the paper's external exposure-rate floor.
baselines/          Non-learned controllers compared in the paper (fixed rates, PI, AIMD, MPC-RH, adaptive forecasting,
                    the calibrated static rule, and the hindsight DP reference) plus the paired evaluation harness.
workload/           Synthetic load-profile generator (diurnal/bursty/peak/idle), used by the simulator lane.
data_pipeline/      Turns the raw public Backblaze and Tencent datasets into the tables the other lanes consume.
agent/              Out-of-paper-scope: an independent RL (PPO) controller exploration from the broader EL project.
CLAUDE.md           Project context and conventions for AI coding assistants used during development.
```

Generated/derived data (`data_pipeline/data/`, `hazard/artifacts/`, `runs/`, etc.) is gitignored by design — see `.gitignore` — and is regenerated locally per the instructions in each lane's own docs, not committed.

## Datasets and data availability

Two third-party public datasets are used and are **not** stored in this repository:

| Dataset | Used for | Shape | License / terms |
| --- | --- | --- | --- |
| [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data), 2022 | External SMART hazard floor (Section IV) | 365 daily CSVs (364 used), ~28 GB | Published by Backblaze; cited as source, not resold |
| [Tencent Cloud Volume Workload Traces](https://github.com/Tencent/Cloud-Volume-Workload-Traces) | Foreground load profiles | 16,296 per-disk trace files, ~7.3 GB | Used under Tencent's own publication terms |

All simulator code, controller implementations, the hazard model, trace-processing scripts, the dynamic programming solver, and all raw CSV/JSON telemetry underlying the paper's tables and figures are in this repository. What was selected from each raw dataset, and why, is documented in `data_pipeline/A1_DECISION.md` (Backblaze) and `data_pipeline/PREPROCESSING.md` (both).

**IEEE DataPort:** a versioned snapshot of this repository's data is being deposited on IEEE DataPort for long-term archival alongside the paper; the DOI will be added here once assigned.

## Known limitations

These are the limitations that bear directly on the paper's claims. (The broader simulator/RL lane has its own, separate limitations list — see [Project history](#project-history-the-broader-experiential-learning-project).)

- The P30 causal-isolation throughput match in the original campaign (Table 4c) is looser (16-20%) than the E10 campaign's (<1%); a subsequently rerun, tighter-matched (3.6%) P30 replication reconfirms the same negligible-timing-effect conclusion (Section III-B).
- A third, VM-level bursting mechanism (distinct from disk-level burst credits) is not ruled out as a contributor to the persistent post-burn latency ramp; flagged as a scope boundary rather than a settled mechanism (Section III-B).
- The 25-trial P30 storm retest (Table 14) is not a set of fully independent replicates — all trials ran sequentially on the same disk — and this is disclosed explicitly in the text rather than treated as i.i.d.
- The hindsight DP reference (`J*`) is an in-model numerical ceiling under discretized actions and perfect workload foresight, not a continuous-state global optimum or a physical lower bound on real cloud hardware (Section IV-C).
- Partition rebuilds validated end-to-end (Section VI) are 2.5 GB, not multi-TB production arrays; reconstructing a full multi-TB array was not run to completion on live cloud hardware (Section VII-A).

## License

The code, harnesses, and analysis scripts in this repository are released under the [MIT License](LICENSE).

**Open item:** a LICENSE file has been added with MIT as a reasonable default for research code, but this hasn't been confirmed with all authors or checked against any RVCE institutional policy on EL-project IP — see the note at the top of this README's issue list below before treating this as final.

Third-party datasets referenced above (Backblaze, Tencent) remain under their own original terms and are not relicensed by this repository.

## Citation

A full BibTeX entry with volume/page numbers will be added once the paper is formally published; in the meantime:

```bibtex
@article{shreyas2026raid6,
  author  = {Shreyas, Aniruddh and Rai, Aryan and Prabhu, Aakarsh and Rajesh, Aditi and Shettar, Rajashree},
  title   = {When Static Latency Models Fail: Characterizing Cloud {RAID-6} Recovery and Controller Performance},
  journal = {IEEE Access},
  year    = {2026},
  volume  = {14},
  doi     = {10.1109/ACCESS.2026.DOI}
}
```

## Acknowledgments

This work received no external funding. In accordance with IEEE policy on AI-generated content, the authors disclose that AI coding assistants (Claude Code and Antigravity coding agents) assisted with drafting simulator wrappers, testbed harnesses, analysis scripts, and manuscript prose. The authors designed every experiment, audited all code, and verified every table, figure, and numerical claim directly against logged CSV and JSON artifacts in this repository, and take full responsibility for the entire manuscript and its accompanying code.

---

## Project history: the broader experiential-learning project

Everything below this line documents the wider RVCE EL project this paper grew out of — including lanes (`agent/`'s RL controller, the fitted hazard model's engineering history, the synthetic simulator) that are **not** part of the published paper's claims. Kept for provenance and for anyone extending this work.

### Datasets (engineering detail)

**Backblaze selection (A1):** calendar year 2022; four drive models (ST4000DM000, ST8000NM0055, ST12000NM0008, TOSHIBA MG07ACA14TA); 1,770 failures over 33,052,284 drive-days, a pooled annual failure rate of 1.95%. One raw file, `2022-12-10.csv`, is excluded because every row in it is dated 2022-12-11.

**Tencent selection (B5):** four load profiles (idle, diurnal, bursty, peak), each one 288-row 24-hour replay chosen from the real traces, with a provenance sidecar per profile.

### Engineering lane status (as of 2026-11-19)

A full `python -m pytest -q -rs` run passed 1,872 tests with 16 skips (9 gated on `--runslow`, 7 on an unset `ISM_ENV_FACTORY`). The acceptance checker (`data_pipeline/check_outputs.py`) reports `RESULT: PASS` in `--committed-only` mode on a clean clone, and in full mode once the Backblaze/Tencent outputs are regenerated locally.

| Area | Task | Status |
| --- | --- | --- |
| Interface | Frozen contract v1.4.0 | Done |
| Simulator | Episode, latency model, safety filter, scenarios, stress | Done |
| Baselines | Fixed-rate and heuristic controllers, evaluation harness | Done |
| Risk (placeholder) | `hazard/v0.py` constant-rate + SMART multiplier | Done; no longer the simulator's default |
| Risk (fitted) | `hazard/v1.py` — 25-model XGBoost bootstrap ensemble, isotonic calibration | Done; wired in as default (A5) |
| Data B0-B6 | Repo scaffold through acceptance checker | Done |
| Risk A1-A5 | Data window through fleet-feature generator | Done (decision records still read "proposed") |
| Control (RL) | PPO controller training, forecast-PPO, barrier method | Explored; forecast-PPO's apparent win over the rule baseline reverses under sampled/OOD evaluation (`agent/FORECAST_PPO_DECISION.md`, `agent/WORKLOAD_SELECTION_DECISION.md`) — **not part of the paper's claims** |

### Getting started (full engineering pipeline)

**Clone and verify without the bulk data** (normal state for a fresh clone):

```bash
python -I data_pipeline/check_outputs.py --committed-only
python -m pytest data_pipeline/tests -q
```

**Regenerate the data pipeline.** Download the raw datasets into `data_pipeline/data/raw/` as `backblaze_2022Q1` ... `backblaze_2022Q4` and `tencent/`, then from inside `data_pipeline/`:

```bash
python -I backblaze/extract.py          # B1
python -I backblaze/timelines.py        # B2
python -I backblaze/labels.py           # A2
python -I tencent/extract_load.py       # B3 (memory-hungry)
python -I tencent/build_disk_index.py   # B4
python -I tencent/build_profiles.py     # B5
python -I data_pipeline/check_outputs.py
```

**Fit the hazard model (optional, A3).** Needs `data_pipeline`'s outputs already regenerated.

```bash
pip install -r hazard/requirements.txt
python -m hazard.fit_v1     # ~95 min on a laptop GPU; falls back to CPU
```

Writes `hazard/artifacts/v1/` (gitignored, ~218 MB) and regenerates `hazard/manifest.json`.

### Known limitations (engineering/simulator lane)

- The latency model is an idealization of one shared queue, not calibrated against any device (`sim/LIMITATIONS.md` is the authority).
- The Backblaze selection is one calendar year and two vendors, with no vendor held out from the main split (a stricter vendor-level holdout is reported separately in the paper).
- The train/val/test split is not time-forward; splits overlap in dates.
- `ACTIONS_MBPS` is a prototype action set, illustrative rather than measured device limits.
- A3's 25 boosters all hit their round cap; early stopping never fired.
- A5's fleet generator samples each feature column independently; a generated drive does not reproduce real same-day cross-column correlations.
- Full detail: `sim/LIMITATIONS.md`, `hazard/A3_DECISION.md` through `A5_DECISION.md`, `agent/*_DECISION.md`.

### Working agreements

- One branch per task, named `<lane>/<task>-<slug>`; open a PR into `main` rather than pushing directly.
- The contract in `contracts/` is frozen; changing it needs agreement from every lane that consumes it plus a version bump in `INTERFACES.md`.
- Every generated output is hash-pinned in a `manifest.json`; never hand-edit a hash.
- Decisions are recorded, not remembered: a choice about data or method goes into a decision record with its numbers, rejected alternatives, and limits.

### Key documents

| Document | What it answers |
| --- | --- |
| `contracts/INTERFACES.md` | Every shared constant and shape, and why each was chosen |
| `sim/LIMITATIONS.md` | What the simulator does not model |
| `data_pipeline/PREPROCESSING.md` | What every pipeline stage did, with its last run's counts |
| `data_pipeline/A1_DECISION.md` / `A2_DECISION.md` | Backblaze data window and the label/split rule |
| `hazard/A3_DECISION.md` / `A4_DECISION.md` / `A5_DECISION.md` | Hazard model fit, evaluation against the placeholder, and simulator integration |
| `CLAUDE.md` | Lane ownership, conventions, code standards |
