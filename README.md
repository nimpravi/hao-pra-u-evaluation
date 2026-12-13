# Pre-Registered Evaluation of Learned Slice Orchestration in 6G

<!-- Zenodo: create a release on GitHub, link the repo in Zenodo, then paste
     the badge Markdown Zenodo gives you, replacing the two placeholders below.
     Use the CONCEPT DOI (always resolves to the latest version), not a
     version-specific DOI. -->
[![DOI](https://zenodo.org/badge/1271378100.svg)](https://doi.org/10.5281/zenodo.20721049)

This repository contains the simulator, pre-registrations, run/analysis
harnesses, and committed result files for a pre-registered
evaluation of a hierarchical agentic slice-orchestration framework
(HAO-PRA-U) against per-regime-tuned baselines.

**Headline finding.** Across a 20-regime sweep, a regime-shift study, and a
predictability sweep, the learned hierarchical framework does **not** beat
well-tuned static over-provisioning. Tuned over-provisioning wins 18 of 20
registered regimes decisively; under regime shift, simple demand-following
adapts best; and when bursts are made anticipable, the framework still wins
no predictability level while reactive control absorbs the benefit. The
contribution is a rigorous, reproducible **negative result** and a set of
strong, reusable baselines.

---

## Why pre-registration

Each study's hypotheses, seeds, parameter grid, statistical decision rule and
metrics were fixed in a pre-registration document before results were observed.
Studies 1 to 3 carry author-declared registration dates (2026-06-11, 2026-06-12,
2026-06-13), recorded in commit 1a6426a, which precedes the commit that added
their results. The Studies 4 to 6 registration documents are undated and were
committed after their results. No registration in this repository is third-party
timestamped, so the ordering is author-attested rather than witnessed. See
preregistrations/NOTICE_A5.md, which also records two unamended post-results
edits found while preparing the revision.

The run harness verifies the SHA-256 of the frozen simulator and generator
against the values pinned in the pre-registration, and aborts on a mismatch. As
of Amendment A5 the pinned set also covers the pre-registration documents
themselves, which it did not before.

---

## Repository layout

```
hao-pra-u-evaluation/
├── preregistrations/        # frozen study designs + pinned artifact hashes
│   ├── SWEEP_PREREGISTRATION.md          # Experiment 1
│   ├── SHIFT_STUDY_PREREGISTRATION.md    # Experiment 2
│   ├── EXPERIMENT3_PREREGISTRATION.md    # Experiment 3
│   └── hashes.txt
├── scripts/                 # shared analysis (Welch significance test, etc.)
├── studies/
│   ├── regime_sweep/        # Experiment 1: 5x4 sweep driver + analysis (+ frozen sim copy)
│   ├── regime_shift/        # Experiment 2: driver + analysis (+ frozen sim copy)
│   └── predictability/      # Experiment 3: generator, run, analysis (+ frozen sim copy)
├── results/                 # committed CSV/JSON that back every number in the paper
│   ├── regime_sweep/
│   ├── regime_shift/
│   └── predictability/
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

**On the duplicated simulator.** `hao_pra_u_sim.py` is intentionally
co-located (vendored) with each study's harness rather than placed in a
shared package directory. This keeps the frozen file **byte-identical**
wherever it is imported, so the SHA-256 pinned in the pre-registration holds
at every call site. All copies share the same hash
(`24f20b81…`); see `preregistrations/hashes.txt`.

---

## Reproducing the results

Requires Python 3.10+ and the packages in `requirements.txt`
(`pip install -r requirements.txt`).

### Experiment 1 — regime sweep (5x4 grid)
```bash
cd studies/regime_sweep
python sweep_driver.py --validate             # anchor cell, seeds 0-1
python sweep_driver.py --workers 8            # full 5x4x10 = 200-cell sweep
python analyze_sweep.py
```

### Experiment 3 — predictability sweep
```bash
cd studies/predictability
python run_experiment3.py --validate          # tripwire: p=0 must show no HAO win
python run_experiment3.py --workers 4         # full 6 x 12 study (heavy)
for f in exp3_results/results_per_seed__p*.csv; do
    python ../../scripts/significance_test.py "$f"
done
python analyze_experiment3.py                 # applies the registered decision rule
```

### Experiment 2 — regime shift
```bash
cd studies/regime_shift
python shift_driver.py --validate             # S0 neutrality control
python shift_driver.py --workers 3            # full study
python analyze_shift.py
```

The harness verifies frozen-artifact hashes on startup and will abort if the
simulator or generator has been modified from the registered design.

---

## Claim-to-artifact map

Every headline number in the paper traces to a committed file produced by a
named command. (Numbers below are from the committed result files in this
repository.)

| Claim in paper | Value | Artifact | Produced by |
|---|---|---|---|
| Tuned static wins the regime sweep | 18/20 decisive | `results/regime_sweep/decision_report.json` | `sweep_driver.py` → `analyze_sweep.py` |
| Under shift, demand-following adapts best; learned hierarchy among worst | GATE 2 outcome | `results/regime_shift/decision_report_shift.json` | `shift_driver.py` → `analyze_shift.py` |
| Predictability sweep: HAO-PRA-U wins **no** level | win_levels = [] | `results/predictability/decision_report_exp3.json` | `analyze_experiment3.py` |
| Forecaster anticipation rises with predictability | AUC 0.48 → 0.69 (p=0 → 1.0) | `results/predictability/forecast_diag.csv` | `run_experiment3.py` |
| Static's lead over Reactive erodes to non-decisive at p=1.0 | p_Welch = 0.105 | `results/predictability/decision_report_exp3.json` | `analyze_experiment3.py` |
| HAO reduces SLA violations but pays a fixed fragmentation cost | SLA t→−3.4; frag t≈13–14 | per-level `results_per_seed__p*.csv` | `significance_test.py` |
| Effect sizes accompany every confirmatory test | e.g. tight-capacity Static vs HAO d=2.61, δ=1.00 | `results/regime_sweep/all_cells.csv` | `effect_sizes.py` |
| Component ablation localizes failure to the architecture, not the predictor | CP (predictor only) best SLA 0.0090 | `results/regime_sweep/decision_report.json` (anchor cell) | `analyze_sweep.py` |
| Negative result robust to objective-weight perturbation | HAO wins 0/20 under all ±50% α₁,α₂ weightings | `results/regime_sweep/all_cells.csv` | `objective_sensitivity.py` |
| p=0 control reproduces memoryless ordering (no regression) | tripwire clean | `decision_report_exp3.json` | `analyze_experiment3.py` |

> The full per-seed predictability CSVs (`results_per_seed__p0.0.csv` …
> `p1.0.csv`) and `results_master.csv` are regenerated by the full
> `run_experiment3.py` run; commit them alongside the report files for a
> complete record.

### Results of Studies 14 to 16

Registrations are in `preregistrations/`, archived before each run (Studies 14 and 15:
https://doi.org/10.5281/zenodo.23444965; Study 16:
https://doi.org/10.5281/zenodo.23459209). All files below are in
`results/nested_validation/` and were produced by the drivers named.

| Study | Status | Files | Driver |
|---|---|---|---|
| 14: Static+Edge confirmation on held-out seeds 11 to 30 | registered | `all_cells_confirm_edge.csv`, `tuned_params_confirm_edge.json` | `confirm_static_edge_driver.py` |
| 15: symmetric regime shift | registered, **void** (S0 control failed); kept for the record, no result is drawn from it | `all_windows_symmetric.csv`, `recovery_curves_symmetric.csv`, `tuned_params_shift_symmetric.json` | `shift_symmetric_driver.py` |
| 16: symmetric regime shift, corrected design | registered | `all_windows_symmetric_v2.csv`, `recovery_curves_symmetric_v2.csv`, `tuned_params_shift_symmetric_v2.json` | `shift_symmetric_v2_driver.py` |

The two `tuned_params_shift_symmetric*.json` files are byte-identical, as
expected: in both studies tuning sees only intervals 0 to 999 of the same
seeds, and the Study 16 correction (Amendment A2) changes the forecasts only
from interval 1000 onward. `shift_symmetric_v2_driver.py` compares the two
files and reports any difference.

---

## Paper

The manuscript is **not** included in this repository (publisher copyright).
This repo holds the code, data, and pre-registrations that back the paper.

> A Pre-Registered Protocol for Evaluating Learned Slice Orchestration,
> with a Case Study on Learned Reserve Control in 6G.
> Not yet published; citation details will be added when it is.

See `CITATION.cff` for citation metadata.

---

## Citation

If you use the simulator or the baselines, please cite **both** the paper
and the archived software.

**Paper** — see `CITATION.cff` for full metadata.

**Software (this repository)** — archived on Zenodo:

> Hegde, P. (2026). *Pre-Registered Evaluation of Learned Slice
>  Orchestration in 6G* [Software]. Zenodo.
>  https://doi.org/10.5281/zenodo.20721049


## License

MIT — see `LICENSE`.
