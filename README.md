# apex-attribution

A **causal attribution metric for Formula 1 drivers** — separating a driver's own
contribution from the car they happened to be driving. Instead of a hand-weighted
box-score sum (à la basketball's PER), the "weights" fall out of a fitted **structural
causal model**, so we can pose the eternal F1 bar argument — *how much is the driver vs.
the machinery?* — formally, as a `do(constructor = X)` intervention holding the driver fixed.

Built on [DoWhy's `gcm` module](https://github.com/py-why/dowhy) over the
[f1db](https://github.com/f1db/f1db) open dataset (CC-BY-4.0).

**Reading map** — each doc has one job (all under [`docs/`](docs/)):

| You want… | Read |
|---|---|
| The concepts, in plain language (causal inference, the teammate trick, Bayesian uncertainty) | [`docs/CONCEPTS.md`](docs/CONCEPTS.md) |
| The system map: data flow, both modelling lines, artifacts, reproduction | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Current state + next action + reproduce commands (fast re-entry) | [`docs/RESUME.md`](docs/RESUME.md) |
| The data schema, DNF taxonomy, verified `gcm`-0.14 API notes | [`docs/SCHEMA_NOTES.md`](docs/SCHEMA_NOTES.md) |
| Running write-up notes: story, results, decisions, bugs, limitations | [`docs/WRITEUP_NOTES.md`](docs/WRITEUP_NOTES.md) |
| The Pearl-style critique + backlog of ideas | [`docs/IDEAS.md`](docs/IDEAS.md) |
| The pitch to upstream this as a DoWhy example notebook (sent: py-why/dowhy#1752) | [`docs/PYWHY_PITCH.md`](docs/PYWHY_PITCH.md) |
| The story as a runnable notebook (zero install) | [`dowhy-f1-attribution`](https://github.com/bolt-chaos/dowhy-f1-attribution) |
| How the project maps onto *The Book of Why* | [`docs/BOOK_OF_WHY.md`](docs/BOOK_OF_WHY.md) |
| The site's JSON artifact schema | [`site/DATA.md`](site/DATA.md) |

This README carries the **status + phase log + headline results** and is the authority on
what's current; the docs above go deep on their one topic each.

## Interactive site

**▶ [bolt-chaos.github.io/apex-attribution](https://bolt-chaos.github.io/apex-attribution/)** — play
with the model in the browser: put any driver in any car, drag the era window, drop a legend into a
modern chassis, trace the teammate chain between any two drivers, and compare careers head-to-head.

The site is **fully static** — no backend. [`scripts/export_site.py`](scripts/export_site.py) bakes
the model down to ~300 KB of JSON in `site/public/data/` (downsampled posterior draws + a
precomputed `E[finish]` mesh for in-browser bilinear interpolation); a Vite + React + TypeScript app
in [`site/`](site/) reads it. It runs on the **joint 2018–2026** model, so the current grid (Cadillac,
Audi, Hadjar at Red Bull, rookie Lindblad) is selectable; 2018–2025 stays on the era slider for
comparison. While a season is still being raced, features whose selection leans on it show an inline
caveat — driven by a `partialSeason` field the exporter derives from f1db's real round counts, so it
cleared itself when 2026 finished. Every query is either a lookup into posterior draws or a smooth
function of `(skill, pace)`, so nothing needs Python at runtime. See
[`site/DATA.md`](site/DATA.md) for the artifact schema. A GitHub Actions workflow rebuilds and
deploys to Pages on every change under `site/`; regenerate the data locally with:

```bash
.venv/bin/python scripts/export_site.py     # refresh site/public/data/*.json when a model changes
cd site && npm install && npm run dev        # local preview
```

## The notebook: the whole story, runnable, zero install

**▶ [bolt-chaos/dowhy-f1-attribution](https://github.com/bolt-chaos/dowhy-f1-attribution)** — the
project's central lesson distilled into one executed Jupyter notebook: the naive categorical SCM
fails *silently* (Cramér's V 0.84), the diagnosis, the teammate-identified fix, and the honest
caveats — in ~30 s with a single 28 KB data file. Run it without installing anything
([Colab](https://colab.research.google.com/github/bolt-chaos/dowhy-f1-attribution/blob/main/gcm_f1_driver_vs_car.ipynb) /
[Binder](https://mybinder.org/v2/gh/bolt-chaos/dowhy-f1-attribution/main?labpath=gcm_f1_driver_vs_car.ipynb))
or just read it rendered on GitHub. The standalone repo doubles as the dress rehearsal for
upstreaming it as a DoWhy gallery example ([py-why/dowhy#1752](https://github.com/py-why/dowhy/issues/1752));
its CI executes the notebook on every push and enforces the docs-CI runtime budget.

## Why this can work

Two drivers in the same constructor in a season **share the car**, so their head-to-head
difference largely nets out car quality. Because drivers change teams across seasons, those
pairwise comparisons **chain into a connected graph** spanning the grid (the same idea behind
chess Elo and adjusted plus-minus). The novelty over prior mixed-effects work (Bell et al.,
*"Formula for success"*) is **causal**: `gcm` supports interventional and counterfactual
queries — "put driver A in constructor B's car" — that an associational model cannot.

## Status

MVP, built incrementally:

- [x] **(a)** env + data download + schema introspection → [`docs/SCHEMA_NOTES.md`](docs/SCHEMA_NOTES.md)
- [x] **(b)** clean per-result dataframe with the teammate-connected-component filter
- [x] **(c)** DAG definition (`networkx.DiGraph`) → [`scripts/dag.py`](scripts/dag.py), [`figures/dag.png`](figures/dag.png)
- [x] **(d)** mechanism fitting (`gcm.auto.assign_causal_mechanisms`, `gcm.fit`) → [`scripts/fit_model.py`](scripts/fit_model.py)
- [x] **(e)** validation (`gcm.evaluate_causal_model`, `falsify_graph`) → [`scripts/validate_model.py`](scripts/validate_model.py), [`outputs/validation_report.txt`](outputs/validation_report.txt)
- [x] **(f)** attribution (`intrinsic_causal_influence`) + counterfactual driver-swap demo + unified metric → [`scripts/attribution.py`](scripts/attribution.py), [`outputs/attribution_report.txt`](outputs/attribution_report.txt), [`figures/attribution_diagnostic.png`](figures/attribution_diagnostic.png)

**v1 scope:** 2022–2025 (single-ish regulation era), the 25-driver largest teammate-connected
component. Known limitations (selection confounding, latent skill/pace, DNF censoring, era
effects) are documented in `docs/SCHEMA_NOTES.md` and handled explicitly, not papered over.

## Headline finding (v1): the machinery works, but the attribution is not identified

The full gcm pipeline runs end-to-end — ICC, interventional/counterfactual car-swaps, and the
reliability-combined "expected finish including breakdown risk" metric. **But v1 fails the
project's own sanity check** (under modern regs the *car* should dominate): both ICC and the
interventional spreads put almost all weight on the **driver** (ICC: driver 45% vs constructor
1.3%; swapping Verstappen's car moves him ~2 positions, swapping the driver in a Red Bull moves
it ~8 — see `figures/attribution_diagnostic.png`).

**Why:** each driver is nested in ~one constructor (Cramér's V 0.84), so the raw categorical SCM
cannot separate latent skill from latent car pace and dumps the car's pace onto driver identity.
The teammate structure was used only to pick a connected cohort, **not** to identify relative
skill. The signal *is* in the data — a simple teammate-contrast anchor recovers a believable
ranking (Verstappen, Alonso, Norris on top; Sargeant/Latifi/Stroll at the bottom) — the SCM as
specified just can't extract it.

**Fix (deferred, out of v1 scope):** a hierarchical latent skill/pace model that estimates
constructor-level car pace and driver-level skill as separate parameters (identified via those
teammate contrasts) and feeds them into the SCM. **Do not trust the v1 attribution numbers.**

## v2 (in progress): the hierarchical latent skill/pace model

Building the deferred fix in [`v2/`](v2). Phase 1 — **identification works**:

- [x] **quali-pace data** ([`v2/build_quali.py`](v2/build_quali.py)) — per-entry % gap to pole, the
  cleanest car-equalized skill signal; same connected cohort as v1.
- [x] **hierarchical PyMC fit** ([`v2/fit_skill.py`](v2/fit_skill.py)) — robust crossed random
  effects `pct_gap = skill[driver] + pace[constructor-season] + noise`. Teammates share `pace`,
  drivers switching teams chain the scales, sum-to-zero anchors skill. Converges (R-hat 1.00) and
  recovers a **believable skill ranking** (Verstappen clear #1, then Leclerc/Norris/Russell/Sainz;
  Stroll/Sargeant/Latifi last — see [`figures/v2_driver_skill.png`](figures/v2_driver_skill.png))
  with car pace cleanly separated. This is exactly what v1's raw-categorical SCM could not do.
- [x] **feed latents into the SCM** ([`v2/build_scm_data.py`](v2/build_scm_data.py),
  [`v2/attribution_v2.py`](v2/attribution_v2.py)) — categorical nodes replaced by continuous
  `driver_skill`/`car_pace` (now only corr 0.49, so separable). Re-ran the race-outcome ICC +
  counterfactuals → [`figures/v2_attribution_diagnostic.png`](figures/v2_attribution_diagnostic.png).

**v2 phase 2 result — big improvement, not yet a full fix.** The car effect is restored from v1's
flat line (ICC car 1.3%→6.5%; sweeping Verstappen across cars now spans ~4.5 positions, not ~1;
counterfactual swaps move sensibly — Albon Williams→Red Bull P13→P10). **But car-dominance still
isn't reproduced**: driver skill still leads car pace ~5:1 in ICC. OLS standardized betas confirm
this lives in the *latents*, not gcm (`finish ~ skill 0.56, pace 0.20`). The race attribution
inherits the quali-stage split, where residual skill/pace entanglement (corr 0.49) and
thinly-connected backmarkers (Latifi/Sargeant absorbing Williams) overstate driver skill.
**Phase 3 — propagate posterior uncertainty** ([`v2/uncertainty_propagation.py`](v2/uncertainty_propagation.py)).
Re-ran the ICC over 30 *joint* posterior draws (skill+pace from the same draw, respecting their
anti-correlation) instead of using point means → [`figures/v2_uncertainty.png`](figures/v2_uncertainty.png).
Result: car share 6.5%→median **9.7%** (90% CrI [5.3, 17.0]); driver 31.6%→**34.7%** [25.2, 42.1];
driver:car ratio 4.9x→**3.8x** [1.8, 7.8]. So propagating uncertainty shifts *modestly* toward the
car and shows the split is **not sharply identified** — but it does **not rescue car-dominance**:
the driver leads in every draw. That's informative — it localizes the remaining bias **upstream**
in the quali-stage skill identification (which SCM-stage uncertainty can't undo), not in
overconfident point estimates.

**Phase 4 — widen the era to 2018–2025 → car-dominance reproduced.** ✅ The narrow era fragments
into 3 teammate components; **2018–2025 is a single 41-driver component**, so car pace and driver
skill are properly de-confounded (e.g. Albon now spans Red Bull/Toro Rosso/Williams). Re-running the
*whole* pipeline on the wider era flips every metric to car-dominant:

| metric | v1 (categorical) | v2 narrow 2022–25 | **v2 wide 2018–25** |
|---|---|---|---|
| quali variance (systematic) | — | car 46% / driver 54% | **car 89% / driver 11%** |
| ICC car vs driver (race) | 1.3% vs 45% | 6.5% vs 31.6% | **36.5% vs 14.4%** ✅ PASS |
| OLS `finish ~ skill, pace` | — | 0.56, 0.20 | **0.38, 0.43** (car larger) |
| counterfactual (Sargeant→Ferrari) | flat | — | **P12→P4** |

This confirms the phase-3 diagnosis: the driver-heaviness was the **thin-connectivity artifact**,
and full teammate-graph connectivity fixes it. The era is a CLI parameter (`--start/--end/--out-tag`);
2018–2025 artifacts are tagged `_2018_2025`, the 2022–2025 baseline is preserved.
See [`figures/v2_attribution_diagnostic_2018_2025.png`](figures/v2_attribution_diagnostic_2018_2025.png),
[`figures/v2_driver_skill_2018_2025.png`](figures/v2_driver_skill_2018_2025.png).

**Phase 5 — time-varying (per-season) skill** ([`v2/fit_skill_rw.py`](v2/fit_skill_rw.py)). Replaces
the constant career skill with a per-driver **Gaussian random walk across seasons** (temporally
smooth = slowly varying). The data supports a small, real drift (**σ_rw ≈ 0.11%/season**, HDI
excludes 0), and the recovered career arcs are believable — **Verstappen** steadily improving
(−0.55→−1.01), **Vettel/Ricciardo declining**, **Norris/Piastri** maturing, **Hamilton** flat at his
plateau (see [`figures/v2_skill_trajectories_2018_2025_rw.png`](figures/v2_skill_trajectories_2018_2025_rw.png)).
**Car-dominance is robust** to the refinement: race ICC **car 26.6% vs driver 23.0% → PASS**
(interventional car 10.3 vs driver 7.5; counterfactual Albon Williams→Red Bull P13→P7). The split
moves toward parity vs constant-skill (was 36.5/14.4) because season-specific skill legitimately
captures form the career average flattened — a more accurate, more nuanced picture, car still ahead.

**Phase 6 — uncertainty on the current best model** ([`v2/uncertainty_propagation.py`](v2/uncertainty_propagation.py),
now generalized to the time-varying model). The wide+RW point estimate (car 26.6 / driver 23.0) is a
~3-point lead — too close to take on faith. Re-running ICC over 30 *joint* posterior draws gives the
honest picture: **car median 31.9% (90% CrI [23.3, 42.3]) vs driver 21.4% [12.9, 29.3]**, and
**P(car > driver) = 73%** (see [`figures/v2_uncertainty_2018_2025_rw.png`](figures/v2_uncertainty_2018_2025_rw.png)).
So *"the car leads"* is the **modal outcome (≈3 of 4 draws) but not decisive** — the credible
intervals overlap, so the right statement is a **range, not a verdict**: the car is *probably* the
bigger factor, but the data don't pin a confident "car dominates." This appropriately tempers the
point-estimate headline, and is the prerequisite for any future cross-era claim (which would carry
even wider intervals).

**Phase 7 — walk the era back (toward cross-era)** ([`v2/era_connectivity.py`](v2/era_connectivity.py)).
`build_quali.py` now also reads `qualifying_time_millis`, so the skill signal reaches back to **1980**
(pre-2006 single-session quali; 2006+ knockout). Three findings:

- **Connectivity reaches Senna.** A teammate-graph sweep shows the main connected component stays at
  **82–95% of drivers** all the way back to 1980. Extending to ≤1994 places **Senna in the same
  component as Verstappen/Hamilton**; the full 1984–2025 span keeps 217/242 (90%) connected. So
  connectivity is **not** the cross-era blocker. ([`figures/era_connectivity.png`](figures/era_connectivity.png))
- **The split is era-dependent — car-dominance sharpens as the window widens.** Re-running the whole
  pipeline at 2006–2025 (92 drivers, all-knockout era):

  | era | car (median, 90% CrI) | driver | P(car>driver) |
  |---|---|---|---|
  | 2018–2025 (4 yr) | 31.9% [23, 42] | 21.4% [13, 29] | 73% (overlapping) |
  | 2018–2026 (+ new regs, full season) | 40.1% [32, 47] | 14.0% [10, 20] | **97%** (separated) |
  | 2006–2025 (20 yr) | 43.6% [35, 48] | 12.4% [6, 15] | **100%** (separated) |

  A 20-year window spans huge car variation (multiple reg eras, dominant vs terrible cars), so the
  car explains more of the finishing-position variance; the converged cost-cap 2018–2025 cars give
  near-parity. **There is no single "X% driver / Y% car" — it depends on the window.** The 2026 row
  is the sharpest demonstration: adding *half a season* of post-reg-reset racing moves the split as
  far as adding twelve extra years does (see the 2026 section below).
- **Believable 20-year career arcs** ([`figures/v2_skill_trajectories_2006_2025_rw.png`](figures/v2_skill_trajectories_2006_2025_rw.png)):
  Hamilton peaks ~2016 then declines; Alonso's McLaren-Honda dip and Aston resurgence; Vettel's decline.

Remaining cross-era blockers (connectivity solved): the 2006 quali-format change (single-session vs
knockout best-lap — the `qt` fallback unifies the column but mixing the two needs care), era-varying
skill spread, and the off-support counterfactual. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) §12.

**Phase 8a — session-consistent quali normalization** ([`v2/build_quali.py`](v2/build_quali.py)
`--gap-method session`). The first cross-era blocker, and a real fix to current results. Instead of
each driver's gap to the race's overall (Q3) pole, measure their gap to the fastest lap **in the same
session** (min over the sessions they reached). This:
- **Removes a measured bias.** Q1-eliminated backmarkers were over-penalized **~0.8%** purely by
  track evolution (their Q1 lap vs the much-faster Q3 pole). Verified: backmarkers shrink ~1.26% vs
  frontrunners ~0.49%. Skill magnitudes become realistic (spread compresses ~1.7%→~1.0%; Latifi
  +0.76→+0.51) with the **ranking order preserved**.
- **Unifies the 2006 format boundary** (pre-2006 single-session reduces to one session) — the
  foundation cross-era needs.
- **Leaves the headline robust:** 2018–2025 attribution is car 26.8% / driver 24.6%, ≈ the pole
  method's 26.6/23.0.

Default stays `pole` (all prior baselines reproduce exactly). (Fit R-hat 1.02, marginally above
target — the session-normalized 4-yr window supports ~zero skill drift, a mild sampling funnel; the
longer-span fits in 8b have more drift to estimate.)

## Does it actually predict? (out-of-sample validation)

A model is only trustworthy if it predicts data it never saw. [`v2/backtest.py`](v2/backtest.py)
fits driver skills on **2018–2023** and predicts every **teammate qualifying head-to-head in the
held-out 2024–2025** — who out-qualifies their teammate, and by how much. Teammates share the car, so
car pace cancels and the gap is a pure skill difference (no future car data needed). Results:

- **Head-to-head accuracy: 67%** race-level, **80%** season-long (vs a 50% coin-flip). The confident
  calls (Verstappen > Tsunoda, Alonso > Stroll, Norris > Piastri) are right; the genuinely close
  pairs are coin-flips — exactly as honest uncertainty should behave.
- **Correlation 0.40** between predicted and actual gaps; beats a predict-nothing baseline on error.
- **Calibration:** the model's credible intervals cover reality at **50%→74%, 80%→92%, 90%→97%** —
  well-behaved but slightly *conservative* (intervals a touch too wide, i.e. the model modestly
  over-states its own uncertainty). See [`figures/backtest.png`](figures/backtest.png).

This is the validation that turns "a model that fits the past" into "a model that predicts the
future" — and it does, for the part it claims to measure (relative driver pace). A stronger,
*prospective* version of this test — scoring the published 2026 forecast against the season as it
actually unfolded — is in [the 2026 section](#the-2026-season-scoring-that-forecast-and-what-the-reg-reset-did-to-the-split).

## Forecasting (Phase B): project the skills forward

[`v2/predict.py`](v2/predict.py) turns the validated capability into a forward-looking forecast.
Skills are carried from each driver's last trained season to a target season via the **fitted
random walk** (a martingale — same expected skill, but the uncertainty widens by
`sqrt(forward_seasons) * sigma_rw`, an honest "we know less about next year" penalty). It emits:

- a **projected driver-skill power ranking** (pure qualifying pace, fastest first, with 90% CrIs)
  — Verstappen clear #1, then Leclerc/Norris/Sainz/Piastri; and
- **per-team teammate H2H predictions** — expected gap + `P(faster driver out-qualifies teammate)`,
  using the same posterior-draw + StudentT race-noise machinery the backtest calibrated. Default
  line-ups are each constructor's last-season pairing; pass `--lineup pairs.json` for a hypothetical
  grid (e.g. two aces in one car). 2026 projection: Verstappen > Tsunoda (P=78%), Alonso > Stroll
  (P=68%), the genuinely close pairs (Norris/Piastri, Bortoleto/Hülkenberg) near coin-flips — exactly
  the honest behaviour the backtest showed. See [`figures/predict_2026.png`](figures/predict_2026.png).

Only teammate H2H is claimed (car cancels, no future car data needed); absolute finishing position
would require the unbuilt target-season cars, so it is not.

## The 2026 season: scoring that forecast, and what the reg reset did to the split

f1db `v2026.23.0` carries the **complete 2026 season** — all 23 rounds, Australia → Abu Dhabi (the
calendar grew from 22 to 23 when Bahrain was reinstated as round 16). It was imported in three steps
(`v2026.11.0` at the summer break, `v2026.15.1` after Azerbaijan, then the full season). Upstream
also made a handful of small corrections to older rows in this release (a duplicated Bottas 2023
qualifying row, some retirement-reason relabels — only Stroll's 2025 Abu Dhabi DNF changes category,
collision → puncture — and a circuit-id rename nothing here uses). Two things fall out — one a
validation, one a result.

**1. The forecast, scored** ([`v2/score_forecast.py`](v2/score_forecast.py)). The 2026 projection above
was published before a single 2026 lap was run, so scoring it against reality is a *genuinely*
prospective test — stronger than the backtest, which merely held seasons out. The forecast model
(`v2_idata_2018_2025_sess_rw.pkl`) is unchanged and nothing was retuned. Against the full season:

- **Season-long teammate H2H: 82% (9/11 pairs)** by the scorer's rule (sign of the season-mean gap);
  race-level **63%** (218 teammate comparisons); correlation **0.66** season-long. The trajectory
  across the three imports was 70% / 58% / 0.39 → 82% / 61% / 0.59 → 82% / 63% / 0.66. Comparable
  to the backtest's 80%/67%, despite 2026 being a new car generation.
- **The confident calls held**: Verstappen > Hadjar (won 13/18), Alonso > Stroll (19/21), Gasly >
  Colapinto (16/23), plus Verstappen > Lawson (3/3) from Lawson's three-race stand-in at Red Bull
  (rounds 12–14). Two lower-confidence calls came in emphatically: Sainz > Albon (19/22) and
  Bearman > Ocon (12/17).
- **82% flatters the forecast — read it as ~64%.** Two of the nine "hits" rest on season-mean gaps
  of 0.02–0.03% while the *count* went the other way: **Antonelli out-qualified Russell 15–8**
  (predicted P=68% for Russell — still the forecast's clearest miss) and Hamilton edged Leclerc
  12–11. Counted by who out-qualified whom more often, the forecast gets **7 of 11**, with one of
  the two scored misses an exact tie (Bortoleto/Hülkenberg 11–11) and the other 12–11 (Pérez over
  Bottas) — both predicted as near coin-flips (P≈51–54%).
- **Honest negative:** mean absolute error **0.39%** still *loses* to a predict-zero baseline (0.37%). The
  reg reset widened the field 2.4× (mean within-race grid SD 0.46% → 1.09%), so real teammate gaps
  got bigger than a converged-era model expects. The skill *ordering* survives; the *magnitudes* are
  mis-scaled. Read accuracy and correlation, not MAE.
- Interval coverage stayed **conservative** (50%→66%, 80%→92%, 90%→97%), same direction as the
  backtest — the model over-states its own uncertainty even across a regulation change.
- Rookies **Arvid Lindblad** and **Rafael Câmara** (four races for Haas in place of Ocon) and
  one-race stand-in Ryō Hirakawa (round 19, also Haas) have no pre-2026 estimate, so their pairings are unscoreable.

See [`figures/forecast_scorecard_2026.png`](figures/forecast_scorecard_2026.png).

**2. The reg reset re-stratified the grid, and the car's share jumped.** 2026 spread the field
wide open — mean quali gap 1.25% (2025) → 2.01%, with Mercedes at ~0.3% and Aston Martin/Cadillac
beyond 4.2%. Re-running the whole pipeline on **2018–2026** (single 43-driver teammate component;
Cadillac, Audi, Lindblad and Câmara all chain in cleanly; R-hat 1.000) moves the measures toward
the car:

| measure (same code, quali-RW latents) | 2018–2025 | **2018–2026** |
|---|---|---|
| interventional car vs driver (positions) | 10.4 vs 7.8 | **12.4 vs 8.6** |
| but-for a podium: car / driver | 93% / 84% | **95% / 80%** (driver figure fragile — see below) |
| OLS `finish ~ skill, pace` | 0.41 / 0.38 (skill ahead) | **0.37 / 0.44** (pace ahead) |
| ICC car / driver, P(car>driver) | 31.9 / 21.4, 73% | **40.1 / 14.0, 97%** |

With the full season in, the interventional gap widened (11.9 vs 9.4 after 15 rounds → 12.4 vs
8.6), OLS `pace` pulled further ahead of `skill`, and the ICC shares held (38.7 / 13.9 → 40.1 /
14.0; P(car>driver) 100% → 97%, one of 30 posterior draws now puts the driver ahead). This is the
era-dependence finding sharpened — **one season** of post-reset racing shifts the split about as far
as adding twelve earlier years does. It is emphatically **not** evidence that drivers got worse in
2026; it is the same drivers measured against a much wider spread of cars.

**The driver's podium-necessity number is not stable enough to read a trend from.** It went
57% → 65% → 80% across the three imports on quali-RW and 61% → 64% → 79% on the joint model, which
looks like the driver recovering. It is not: on the joint model the entire last jump comes from where
the counterfactual "median driver" happens to sit. Adding a 43rd driver (Câmara) moved that median
by 0.012% of lap time, and the gradient-boosted `finish_pos` mechanism is a step function of skill,
so the answer swings between **50% and 79%** as the reference moves by a few hundredths of a percent
(the 15-round data shows the same 47–69% wobble). It is *not* seed noise — eight seeds give an
identical 90 / 79. Averaged over a ±0.045% band of reference skills, driver necessity is **57% at
15 rounds and 60% at 23**, and car necessity ~91% at both. So the defensible reading is
**car ≈ 90%, driver ≈ 60%, essentially unchanged by the last eight races**; the single-reference
figures are reported as the pipeline produces them, and making the reference robust (band-average,
as `era.json` already averages fits) is a follow-up.

**On the joint (race-pace) model — the one the site runs on** — R-hat 1.010, `rho` +0.92. Necessity
(single reference, see above) moves **car 84% / driver 64% → 90% / 79%**; interventional car 13.3 →
**12.8** vs driver 9.5 → **8.0**; OLS `pace` 0.50 → **0.52** vs `skill` 0.33 → **0.31**. The site's
per-era ICC shares (`era.json`) are the mean of 5 seeded SCM fits, because a single fit is unstable:
gcm's auto-assignment flips `finish_pos` between a linear and a gradient-boosted mechanism depending
on the seed, which alone moves the car share by 2.5–4.5pp (between-fit SD, shipped as `carPctSd`).
On that measure 2018–2026 now reads car **40.7%** (sd 2.9) / driver **14.2%** (sd 1.6), up from
35.9 / 15.6 at 15 rounds. Seeds are per era, so the three unchanged eras re-exported byte-identically.
The robust statement is the *ratio*: the driver's contribution shrinks against a much wider spread
of cars.

**The season is complete**, so the partial-season caveat is gone (`manifest.partialSeason` is `null`
and the site's inline note cleared itself). One year of a new formula is still one year: the new
constructors' pace and the rookies' skill rest on a single season, and Câmara's on four races. The
2018–2025 artifacts are preserved unchanged as the converged-era baseline. Not re-run on 2018–2026:
`backtest_race.py`, `unified_metric.py`, `insights.py`, and the cross-era model (all still 2025-ending).

**Over-/under-rated drivers** ([`v2/insights.py`](v2/insights.py)) — the fun question the model
uniquely answers: *is a driver flattered or robbed by their machinery?* For each driver it contrasts
their **actual** average finish (reputation, car included) with where the SCM says they'd finish on
their own skill in an **average car** (`do(car_pace = median)`). The gap is the car effect in
finishing positions: Hamilton/Piastri/Bottas/Pérez are *flattered* (dominant cars worth ~+4 places),
while Albon/Sargeant/Bortoleto are *held back* by weak machinery. A pace-vs-results table keeps it
honest ("over-rated" means results overstate the driver's share, not that they lack skill — Hamilton
is flattered yet still pace-rank #5). See [`figures/insights_over_under_2018_2025.png`](figures/insights_over_under_2018_2025.png).

## "Senna in a modern Red Bull" (Phase B, illustrative only)

The crowd-pleaser — and the most caveated thing in the repo ([`v2/cross_era.py`](v2/cross_era.py)).
The obstacle is the **era scale**: a driver's skill is a % qualifying gap to the field, but the
field's *spread* has collapsed (grid SD ~0.71% in 1988–94 vs ~0.25% in 2018–25 as cars and drivers
converged), so a raw −1.3% gap in 1990 is **not** the same achievement as −1.3% in 2024. We make the
assumption visible by showing two translations side by side:

- **naive** (raw skill, no adjustment) — meaningless, shown only to demonstrate why: it scatters the
  legends from P2.5 to P11.4 in the same car; and
- **era-normalized** (z-score) — how many SDs the legend led *their* field, mapped onto the modern
  field's spread. Senna was **−2.18 SD** ahead → modern-equivalent skill ≈ −1.59%, a hair past
  Verstappen's 2024 −1.51%.

Fed (with the real `red-bull@2024` car pace) through the modern race-outcome SCM, the era-normalized
greats all land **≈ P3–3.6**, right alongside Verstappen's P3.4 — *utterly dominant but not
physically impossible.* **Caveats are loud and in the output:** this is an off-support extrapolation,
not an identified effect; cross-era skill rests on the era-scale assumption; and the source skill
model is at R-hat 1.04 (not fully converged). The honest answer to the bar argument is "a
front-running, title-winning combo — with an asterisk." See [`figures/cross_era.png`](figures/cross_era.png).

## Two abilities: qualifying pace vs racecraft (race pace as a 2nd signal)

So far skill was identified from **qualifying only**. [`v2/build_race_pace.py`](v2/build_race_pace.py)
adds a **race-pace** signal (`race_pct_gap` = % time deficit to the winner; same teammate-cancels
logic, noisier), and [`v2/fit_skill_joint.py`](v2/fit_skill_joint.py) fits a model where each driver
has **two correlated latent abilities** — `quali_skill` (Saturday) and `racecraft` (Sunday) — linked
by a soft LKJ prior so each is identified by its own data (the random-walk + teammate machinery,
twice). Race pace gets its own larger noise term, so it's a complement, not a replacement.

Result (2018–2025, **R-hat 1.01 — converged**): the two abilities are **highly correlated,
`rho = +0.92`** (90% CrI [0.82, 0.99]) — one-lap pace strongly predicts race pace — but with a small
real residual. The per-driver `racecraft − quali_skill` **"qualifying-merchant" delta** has credible
mid-grid signal: **Pérez races better than he qualifies** (quali ~P14 pace → racecraft top-7),
Tsunoda/Bottas/Albon read as quali specialists. **Honest caveat (in the output):** the deltas are
small vs noise and **lapped-car sensitive** (a `--drop-lapped` sensitivity moves the racecraft
ranking, Spearman ~0.78); the backmarker tail is partly race-gap *compression* (a lapped car can't
lose more), not pure racecraft, and even Verstappen's "races better" softens when lapped cars are
dropped. See [`figures/v2_skill_joint_quali_vs_race_2018_2025_joint.png`](figures/v2_skill_joint_quali_vs_race_2018_2025_joint.png).

**Does racecraft predict?** [`v2/backtest_race.py`](v2/backtest_race.py) repeats the out-of-sample
test for race pace: fit on **2018–2023**, predict held-out **2024–2025** teammate race-pace H2H.
Result: **race-level 52%** (barely above coin-flip — single-race pace is dominated by strategy/traffic
noise), but **season-long 60%** and **correlation 0.46** (above even the quali backtest's 0.40)
confirm the signal is real, just noisier. Every confident call lands — Verstappen ≫ Tsunoda/Pérez,
Alonso > Stroll, Norris > Piastri — and the misses are genuinely close pairs. So racecraft is a real,
predictive-but-noisy signal: trust it season-long, not race-by-race. See [`figures/backtest_race.png`](figures/backtest_race.png).

**Threading it into the attribution** ([`v2/build_scm_data.py`](v2/build_scm_data.py) `--skill-source
race`) shows race pace attributes **more to the car** than qualifying: car median **31.1%** / driver
**13.9%**, **P(car>driver)=100%** (vs the quali-based 73%) — on Sundays the machinery is decisive.

## Incident-proneness: how often a driver throws a result away

Speed isn't the whole of a driver — *not binning the car* is a skill too. The DNF taxonomy already
splits retirements into `mechanical` (charged to the car, never the driver) and `driver_error`
(collision / accident / spun off). [`v2/fit_incident.py`](v2/fit_incident.py) models the per-driver
**driver-error-DNF risk** as a hierarchical logistic (`logit p = alpha + incident[driver] +
hazard[circuit_type]`), with **partial pooling** so rare/short-career rates shrink toward the field
and circuit hazard is controlled (street circuits crash ~30% more).

The headline is the **shrinkage**: raw rates look dramatic (Grosjean 15.8%, Latifi 11.5% vs Norris
2.6%), but once small-sample noise is corrected the credible per-start risks compress to a narrow
**~5.4–7.0%** band with heavily overlapping CrIs — *incident-proneness is real and robustly ordered
(Grosjean/Latifi/Albon worst; Norris/Hamilton/Alonso/Verstappen cleanest) but a smaller effect than
raw rates suggest.* R-hat 1.00. See [`figures/v2_incident_proneness_2018_2025.png`](figures/v2_incident_proneness_2018_2025.png).
(Caveat: attributed to the driver controlling for circuit only — a small car-induced-error component
may fold in.) Per-driver rates are saved to `models/incident_rates_2018_2025.json` for the unified
expected-result metric.

**Unified expected-result metric** ([`v2/unified_metric.py`](v2/unified_metric.py)) folds both DNF
routes into one number: `E_all = (1 − p_mech − p_inc)·E[finish|classified] + (p_mech + p_inc)·DNF`
(combined at reporting only — Option A). It exposes the **incident tax** (positions/race lost to a
driver's own errors), which is *stakes-dominated*: because shrunk incident rates barely vary, the tax
tracks how high a driver would finish, not how often they crash — Verstappen loses the most per race
(~0.9 pos) to a *low* crash rate × a costly fall from P3. A **cleanliness dividend** isolates the
proneness itself (positions saved vs a field-average driver in the same seat): Norris/Hamilton save
the most (~0.06 pos/race), Grosjean/Sainz lose the most (~0.05) — real but tiny, so incident-proneness
is a modest tiebreaker, most valuable when it protects a front-runner's podium. See
[`figures/v2_unified_metric_2018_2025.png`](figures/v2_unified_metric_2018_2025.png).

## Putting the confounder in the graph — and why ICC is no longer the headline

A [Pearl-style review](docs/IDEAS.md) flagged two "specification + reporting" fixes, now implemented in
[`v2/attribution_v2.py`](v2/attribution_v2.py):

1. **Specification.** `driver_skill` and `car_pace` were drawn as *independent* roots, but they're
   correlated (~0.5) because good drivers are hired into good cars. We put that confounder *in the
   graph* via the hiring edge `driver_skill → car_pace` (`--hiring-edge`, default on).
2. **Reporting.** Demote ICC (the variance share) from headline to a descriptive number, and lead
   with the graph-**robust** measures.

**Why it matters — the striking result:** ICC assumes *independent* root noise, so adding the hiring
edge **swings the split ~25pp — from car 26% / driver 16% to car 1% / driver 58%, flipping the
verdict** — while the interventional car-vs-driver spread moves **0.0 positions**. The `do()`-sweeps
and counterfactuals set *both* roots, so they're invariant to how the confounding is modelled; only
the variance share isn't. So the earlier "car dominates X% by ICC" headline was partly an
independent-roots **artifact**.

**The graph-robust answer (wide era, race pace):** by every measure that doesn't depend on the
confounding spec, the car and driver are **near-parity, car slightly ahead** — interventional car
**10.6** vs driver **10.1** positions; OLS `finish ~ pace 0.47 > skill 0.35`; and a new **rung-3
necessity query** ("would this podium have happened *but for* the car / the driver?") says a podium
needs the **car 82%** vs the **driver 68%** of the time (Räikkönen/Bottas/Piastri most car-dependent;
Alonso/Verstappen most driver-dependent). See [`figures/v2_necessity_2018_2025_joint.png`](figures/v2_necessity_2018_2025_joint.png).
ICC is kept only as a clearly-caveated descriptive number.

**Errors-in-variables — correcting the estimated-latents bias** ([`v2/attribution_eiv.py`](v2/attribution_eiv.py)).
`driver_skill`/`car_pace` are posterior *estimates* fed into the finish regression as if exact —
a measurement-error problem that **attenuates** the noisier latent's coefficient. Using the posterior
draws to estimate the error covariance and applying the standard multivariate correction: the
**driver** latent is the noisier one (reliability **0.78** vs the car's **0.93**), so de-attenuation
raises the *driver* — standardized `finish ~ skill+pace` goes from naive **0.35 / 0.47** to corrected
**0.40 / 0.40 (parity)**. So the attenuation was suppressing the *driver*, not the car; correcting it
confirms car ≈ driver rather than rescuing the car. See [`figures/v2_eiv_2018_2025_joint.png`](figures/v2_eiv_2018_2025_joint.png).

## Setup

```bash
brew install python@3.12
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

python scripts/download_data.py      # caches f1db SQLite under data/ (pinned: v2026.23.0)
python scripts/build_dataset.py      # writes data/f1_results.parquet (+ .csv)
```

The `data/` artifacts are reproducible and untracked; `data/f1db.version` records the pinned
release. Verified env: Python 3.12, `dowhy==0.14` (see `requirements.txt` for the full pin set).

## Data attribution

F1 data from [f1db](https://github.com/f1db/f1db), licensed CC-BY-4.0.
