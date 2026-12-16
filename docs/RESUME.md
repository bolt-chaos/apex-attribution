# RESUME — current state & next action

One-screen handoff for picking this project back up. Full detail: `README.md` (phase log),
`ARCHITECTURE.md` (system map + §12 cross-era roadmap), `SCHEMA_NOTES.md` (data).

## What this is
A causal driver-vs-car attribution metric for F1 — separate a driver's contribution from the car,
answered as `do(constructor = X)` holding the driver fixed. DoWhy `gcm` SCM + a hierarchical
Bayesian (PyMC) latent skill/pace model, over the f1db dataset.

## Where we are (current best model)
**v2, time-varying skill** (per-driver per-season Gaussian random walk on qualifying pace) →
posterior `skill`/`car_pace` fed into the gcm SCM as continuous nodes. This reproduces the known
**car-dominant** split with believable driver rankings and career arcs.

**Key result — the split is ERA-DEPENDENT** (no single "X% driver / Y% car"; it depends on how much
car variation the window spans):

| era | car (median, 90% CrI) | driver | P(car>driver) |
|---|---|---|---|
| 2018–2025 (4 yr) | 31.9% [23, 42] | 21.4% [13, 29] | 73% (overlapping) |
| 2018–2026 (+ new regs, full season) | 40.1% [32, 47] | 14.0% [10, 20] | 97% (separated) |
| 2006–2025 (20 yr) | 43.6% [35, 48] | 12.4% [6, 15] | 100% (separated) |

`v1/` (categorical SCM) is the documented baseline that **fails** identification — do not trust v1 numbers.

## Reproduce (era is a CLI param everywhere; artifacts tagged by era)
```bash
.venv/bin/pip install -r requirements.txt
python scripts/download_data.py && python scripts/build_dataset.py --start 2018 --out-tag _2018_2025
python v2/build_quali.py --start 2018 --out-tag _2018_2025
python v2/fit_skill_rw.py --data data/f1_quali_2018_2025.parquet --tag _2018_2025_rw   # PyMC
python v2/build_scm_data.py --results data/f1_results_2018_2025.parquet \
    --idata models/v2_idata_2018_2025_rw.pkl --out data/f1_scm_v2_2018_2025_rw.parquet
python v2/attribution_v2.py --data data/f1_scm_v2_2018_2025_rw.parquet --tag _2018_2025_rw
python v2/uncertainty_propagation.py --idata models/v2_idata_2018_2025_rw.pkl \
    --results data/f1_results_2018_2025.parquet --tag _2018_2025_rw   # credible intervals
python v2/era_connectivity.py                                          # teammate-graph sweep

# current-regs view: same chain with --start 2018 --end 2026 / --out-tag _2018_2026 / --tag _2018_2026_rw
python v2/score_forecast.py                                            # score the 2026 forecast vs reality
```
`.pkl`/`data/*.parquet` are gitignored (regenerable); reports/figures are tracked.

## Current focus — a "validate → play → write up" week (plan file)
The core model is done & validated; cross-era hit a fundamental identification wall (8b: old-era
legends shrunk, R-hat 1.04 — NOT committed). So the week's spine is VALIDATION (highest learning +
admissions value), then fun demos, then a write-up.
- ✅ **Phase A — out-of-sample backtest** (`v2/backtest.py`): fit skills on 2018–2023, predict held-out
  2024–2025 teammate H2H (car cancels). **67% race / 80% season-long accuracy** (vs 50%), correlation
  0.40, intervals slightly conservative (50%→74% coverage). The model predicts the future.
- **Phase B (fun):**
  - ✅ `v2/predict.py` — forecast a season's teammate H2H from skills projected forward via the RW
    (`sqrt(forward)*sigma_rw` uncertainty widening). Emits a projected skill power-ranking + per-team
    H2H (expected gap + P(out-qualifies), backtest-calibrated noise). Default = last-season line-ups;
    `--lineup pairs.json` for hypotheticals. 2026: Verstappen > Tsunoda P=78%, close pairs ≈ coin-flip.
  - ✅ `v2/insights.py` — over-/under-rated drivers: actual finish vs SCM `do(car_pace=median)`
    expected finish → car effect in positions (Hamilton/Piastri flattered ~+4; Albon/Sargeant held
    back). Plus pace-vs-results table and best/worst car ranking. Reuses attribution_v2's SCM.
  - ✅ `v2/cross_era.py` — "Senna in a modern Red Bull", illustrative only. Era-scale fix via
    z-score: legend's SDs-ahead-of-their-field mapped onto the modern field spread (Senna −2.18 SD
    → modern-equiv −1.59%, ≈ Verstappen). Fed with `red-bull@2024` pace through the modern SCM →
    era-normalized greats land ≈ P3–3.6 (vs Verstappen P3.4). Loud caveats (off-support, era-scale
    assumption, source model R-hat 1.04). Uses existing `v2_idata_1988_2025_sess_rw.pkl` — no re-fit.
  - **Phase B complete.** Optional polish: a proper era-varying-σ re-fit to convergence
    (8b, branch `v2-senna-era-fit`) would replace the z-score heuristic; not required for the demo.
- **Phase C (write-up):** `WRITEUP.md` — the narrative (question → naive failure → fix → validation →
  honest limits → fun demos). Lead with validation.

Cross-era detail / staged blockers: ARCHITECTURE §12. Earlier cross-era step 8a (session norm) is done.

Race pace as a 2nd signal (IN PROGRESS): `v2/build_race_pace.py` + `v2/fit_skill_joint.py` fit two
correlated latents (`quali_skill`, `racecraft`), R-hat 1.01, rho +0.92; Pérez races > qualifies,
backmarker tail is lapped-sensitive. Next: thread race latents into the SCM (`build_scm_data.py
--skill-source race`) + an out-of-sample race-pace backtest (`backtest_race.py`).

Driver-error-DNF / incident-proneness (DONE): `v2/fit_incident.py` — hierarchical logistic
(driver + circuit hazard), partial-pooled. Shrinkage compresses raw rates (Grosjean 15.8%, Norris
2.6%) to a narrow ~5.4-7.0% band (real but modest; ordering robust). R-hat 1.00. Saves
`models/incident_rates_2018_2025.json`, folded into `v2/unified_metric.py` (E_all = finish +
mechanical + incident risk). Incident tax is stakes-dominated (Verstappen loses most/race to a low
crash rate × costly fall); cleanliness dividend (proneness only) tiny — Norris/Hamilton save
~0.06 pos/race. Incident-proneness = real but modest tiebreaker.

2026 data (DONE, f1db pin `v2026.11.0`): first half of 2026 (rounds 1–11, to the summer break)
imported. Two results. (1) `v2/score_forecast.py` scores the pre-season 2026 forecast against
reality — a truly prospective test, nothing retuned: **70% season-long teammate H2H (7/10)**, 58%
race-level, corr 0.39; confident calls held (Verstappen > Hadjar, Alonso > Stroll), clearest miss is
**Antonelli beating Russell** (predicted P=70% the other way). Honest negative: MAE 0.42% loses to a
predict-zero baseline because the reg reset widened the field 2.6× (grid SD 0.46% → 1.19%) — ordering
survives, magnitudes are mis-scaled. (2) The reset re-stratified the grid, so 2018–2026 shifts hard
toward the car (necessity: driver 84% → 57%; OLS pace overtakes skill; ICC P(car>driver) 73% → 100%).
**Caveat: half a season** — refresh when 2026 completes. 2018–2025 artifacts preserved as the
converged-era baseline.

**Refreshed to f1db `v2026.15.1` (2026-09-27): rounds 1–15 of 23** (Bahrain reinstated as R16;
2018–2025 rows byte-identical). Forecast scorecard: season-long **82% (9/11)**, race 61%, corr 0.59.
Caveat: Russell/Antonelli now counts as a "hit" on a 0.01% mean gap, but Antonelli leads 10–5, so
the honest figure is ~73%. MAE 0.41 still loses to predict-zero (0.38). Lawson drove the Red Bull in
R12–14. Quali-RW 2018–2026 (R-hat 1.000 after `--tune 3000 --draws 1500`; the default tune gave
1.020): necessity car/driver 92/57 → **96/65**, ICC 38.7 [33, 51] / 13.9 [7, 21]. Joint (site)
R-hat 1.010: masthead hook 91/61 → **84/64**. Incident model re-fit on 2018–2026 (R-hat 1.000).
FIXED (follow-up PR): `era.json` ICC used to jitter 3–6pp between exports. The dominant cause was
not ICC sampling (SD ~1pp) but gcm auto-assignment flipping `finish_pos` between LinearRegression
and HistGradientBoosting by seed. Each era now averages `ICC_FITS=5` seeded fits and ships
`carPctSd`/`driverPctSd`. `section_seed(key)` gives every export section its own stream, so
re-exports are byte-identical (only `manifest.generated` changes). The export takes ~4 min (was ~2).
The same flip moved the car-swap `finish_mesh` by 1.8 positions on average (max 5.6) between seeds.
Both meshes (main + cross-era) now average `MESH_FITS=10` fits, which are stable to ~0.4 positions,
with the per-cell sample budget split across fits. Export takes ~7 min (was ~2). NOT changed: the
ICC in `attribution_v2.py` reports is still a single fit, but ICC is never headlined there.

**2026 COMPLETE — refreshed to f1db `v2026.23.0` (2026-12-16): all 23 rounds.** Full chain re-run on
2018–2026 (43 drivers, Câmara new; quali-RW R-hat 1.000 with `--tune 3000 --draws 1500`, joint 1.010,
incident 1.000). Upstream also corrected a few older rows (Bottas 2023 R10 duplicate quali row,
reason relabels; Stroll 2025 R23 collision → puncture is the only category change; `sochi` →
`sirius` circuit id, unused). Forecast scorecard, final: season-long **82% (9/11)** by mean-gap
sign, race 63%, corr 0.66, MAE 0.39 vs predict-zero 0.37 — but by COUNT it is **7/11 (~64%)**:
Antonelli beat Russell 15–8 and Hamilton beat Leclerc 12–11 while the mean gap (0.02–0.03%) scores
both as hits. Quali-RW: interventional 12.4 vs 8.6, OLS 0.37/0.44, ICC 40.1 [32, 47] / 14.0 [10, 20],
P(car>driver) 97%. Joint (site): interventional 12.8 vs 8.0, `era.json` 2018–2026 car 40.7 / driver
14.2 (other eras byte-identical), `partialSeason` now `null`.
**KNOWN ISSUE — necessity hook is reference-fragile:** masthead reads 84/64 → **90/79**, but the
driver jump is an artifact. `necessity_query` downgrades to the single median driver; the 43rd
driver moved that median by 0.012% and the HistGB `finish_pos` mechanism is a step function, so
driver necessity swings 50–79% over a ±0.045% reference band (47–69% on the 15-round data). Seeds
don't matter (8 seeds identical). Band-averaged: driver 57% → 60%, car ~91% both. FOLLOW-UP: make
the reference robust (band-average) in `attribution_v2.necessity_query`, then re-export
`necessity.json`. Verified on the joint table; quali-RW (65 → 80) assumed to be the same effect.
Still NOT re-run on 2018–2026: `backtest_race.py`, `unified_metric.py`, `insights.py`, cross-era.

Site moved to 2018–2026 (PR after #56): joint re-fit `_2018_2026_joint` (R-hat 1.020, rho +0.91)
now drives car-swap / arcs / H2H, so Cadillac, Audi, Hadjar-at-RBR and Lindblad are selectable;
2018–2025 kept as an era-slider stop. Masthead necessity hook 82/68 → **91/61**. NOTE the joint-scale
move is MILDER than the quali-RW headline — ICC car share actually dips slightly (35.6→32.4) while
driver drops more (16.3→13.7); it's the RATIO that moves, not a car-share jump. `manifest.partialSeason`
(derived from f1db round counts) drives an inline `PartialSeasonNote` and self-clears when 2026 ends.

Other open threads: (none major outstanding).

## Workflow
Land changes via **PRs, never commit to `main`** (see `CLAUDE.md`). Branch → commit → push →
`gh pr create`. Cross-session memory lives at the Claude project memory dir (auto-loads).
