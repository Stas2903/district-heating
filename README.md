# District heating: forecasting and training-free anomaly detection

A district heating network pipes hot water out to a whole city district and back. For my graduation project
at Hanyang University I built two things on about four years of hourly telemetry from one pumping station:
a **24-hour-ahead forecaster** for the return side of the loop, and an **anomaly detector that needs no labelled
faults**. The detector uses three independent checks: a frozen image model that "looks" at plots of the signal,
hard physical constraints, and agreement across sensors. A vision-language model then breaks ties on the
uncertain cases. I designed and built the anomaly-detection pipeline. The forecasting track began as team
coursework, and the version here is my own rewrite. On the **private real dataset** the forecaster reached
**8.31% sMAPE on 24 h-ahead return mass flow** in a 365-fold rolling-refit backtest (MASE 0.87 against a
same-hour-yesterday forecast). Against statistical pseudo-labels (*not* ground truth), detection recall rose
from **27%** for a faithful paper replication to **80.5%**. The final output was **108 candidate intervals
in four confidence tiers** for an operator to review. Everything in this repository runs on **synthetic data**.

## What this repo shows

- **Diagnosis-driven fixes to a research method.** I started from a faithful replication of a recent
  training-free detector ([VLM4TS](https://arxiv.org/abs/2506.06836)), measured why it underperformed on
  heating data, and fixed the causes: seasonal decomposition, local scaling per slice, and shorter windows.
- **Independent detectors combined by corroboration.** Visual screening on three channels with 2-of-3
  agreement, unioned with physics checks. Confidence tiers come from *which* detectors agree, and a
  language model can never overrule two detectors that already agree.
- **A constrained LLM step.** The arbiter answers four closed-form questions (it never explains causes). It
  has a defensive parser and fails safe to "unclear". Rate limits get backoff. It is validated *without ground
  truth* through consistency checks against signals it never saw. It runs offline with a mock by default.
- **Leakage-aware forecasting.** A direct multi-horizon LightGBM, one model per hour ahead, with a
  rolling-origin backtest whose outlier cleaning is fitted inside each training window. It is compared
  against seasonal-naive baselines.
- **Engineering hygiene.** A one-command demo, a synthetic data generator with ground truth, 148 offline
  tests (under a minute), mutation checks on 11 critical guards, pinned dependencies, and CI.

## Architecture

```mermaid
flowchart LR
    A[Hourly telemetry<br/>synthetic CSV] --> B[Clean<br/>drop missing / zero readings]

    subgraph S1[Stage 1: no language model]
        direction TB
        C[Per channel: temp_return, temp_feed, temp_diff<br/>remove daily / weekly / yearly cycles] --> D[6-month slices, 3-month stride<br/>each scaled to 0..1]
        D --> E[ViT4TS: render 112 h windows as line plots<br/>frozen CLIP ViT-B/16 patch embeddings<br/>multi-scale dissimilarity vs median window]
        E --> G[threshold mean + 2 sigma<br/>merge intervals at most 48 h apart, drop under 6 h]
        G --> H{flagged by at least<br/>2 of 3 channels?}
        P[Physics checks<br/>return hotter than feed<br/>negative energy<br/>mass imbalance] --> U
        H --> U[Union and tiers<br/>T1 agreement + physics<br/>T2 agreement only<br/>T3 physics only]
    end
    B --> C
    B --> P

    subgraph S2[Stage 2: arbiter on T2 + T3 only]
        direction TB
        I[3-panel zoomed image<br/>+ numeric facts] --> J[Arbiter: mock by default<br/>or Gemini via env var<br/>closed-form JSON]
        J --> K[Re-tier<br/>T3 to T1.5 if coherent<br/>T2 to review if artifact]
        K --> L[Consistency report<br/>lift vs hidden tier, stability]
    end
    U --> I
    U -->|T1 untouched| M[Final intervals<br/>for operator review]
    K --> M

    subgraph FC[Forecasting]
        direction TB
        F1[Rolling origin, 24 h horizon] --> F2[Fold-local outlier cleaning<br/>STL residual + IQR]
        F2 --> F3[Direct LightGBM<br/>one model per step]
        F3 --> F4[sMAPE / MASE vs<br/>seasonal-naive baselines]
    end
    A --> F1
```

| Module | Role |
|---|---|
| `heatnet/synth.py` | synthetic series with daily, weekly and yearly cycles, injected faults, dropouts and ground truth |
| `heatnet/cleaning.py`, `deseason.py` | dropout removal; robust MSTL for daily/weekly cycles plus a harmonic yearly fit |
| `heatnet/vit4ts/` | window rendering, CLIP and offline encoders, NumPy scoring |
| `heatnet/physics.py`, `labels.py` | physical-constraint checks; statistical pseudo-labels |
| `heatnet/pipeline.py` | Stage 1 orchestration, channel agreement and tiers |
| `heatnet/arbiter/` | prompt, panels, parser, mock and Gemini arbiters, re-tiering, consistency |
| `heatnet/forecast/` | direct LightGBM, rolling backtest, metrics |
| `heatnet/evaluate.py`, `cli.py`, `figures.py` | evaluation against the synthetic ground truth, the demo command, README figures |

## Quick start

Python 3.12 or newer (developed on 3.13). On minimal Linux images LightGBM also needs the OpenMP runtime
(`apt-get install libgomp1`); desktop systems and GitHub's runners already have it.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt && pip install --no-deps -e .

python -m heatnet demo                  # full run, real CLIP on CPU (~6 min; one-time ~600 MB weight download)
python -m heatnet demo --encoder fake   # offline in ~1 min: pixel stand-in encoder, no torch or network
python -m pytest                        # offline test suite, under a minute
python scripts/mutation_check.py        # each critical guard has a test that fails when it is broken
```

The demo writes `results/eval_results.md` and `results/eval_results.json`, regenerates the figures in
`docs/figures/`, and puts the arbiter's input panels in `outputs/`. A lighter install without CLIP is
`pip install -e ".[dev]"`.

**Real arbiter (optional).** The demo uses an offline mock. To call Gemini instead:

```bash
export ARBITER_PROVIDER=gemini
export GEMINI_API_KEY=YOUR_API_KEY        # see .env.example; never commit a real key
pip install -e ".[gemini]"
python -m heatnet demo --delay-seconds 6  # throttles calls; rate-limit errors are retried after 30 / 60 / 120 s
```

## How the evaluation works

**On real data there is no ground truth.** Nobody had labelled the faults. So the private evaluation relied on
two proxies:

1. **Recall against statistical pseudo-labels.** These come from weekly z-score, weekly IQR and
   rate-of-change detectors with a 2-of-3 vote (`labels.py`). They are a reference set, not the truth, which
   is why the 27% → 80.5% above is labelled that way.
2. **Corroboration instead of accuracy.** An interval flagged by two independent mechanisms (visual
   agreement *and* physics) is stronger evidence than either alone. The arbiter is checked the same way. It
   is never told an interval's tier, so if it judges agreement-backed intervals "coherent" more often than
   physics-only ones, that lift above chance is independent support. Re-asking the same questions gives a
   stability check.

**On synthetic data the faults are known.** Here the demo also reports true event recall and precision.
Below is the committed result of `python -m heatnet demo` (real CLIP encoder, mock arbiter). These are
**synthetic-run numbers, separate from the private results above**:

**Detection against the 11 injected faults** (an event counts as found if any detected interval overlaps it):

| Detector | Intervals | Event recall | Interval precision | Recall vs pseudo-labels |
|---|---:|---:|---:|---:|
| Paper-style baseline (linear detrend, 224 h windows, 1 channel) | 5 | 5/11 (45%) | 5/5 (100%) | 3/10 (30%) |
| Visual only, 2-of-3 channel agreement | 12 | 9/11 (82%) | 10/12 (83%) | 7/10 (70%) |
| Physics checks only | 7 | 3/11 (27%) | 7/7 (100%) | 1/10 (10%) |
| **Full Stage 1** (agreement OR physics) | 15 | **10/11 (91%)** | 13/15 (87%) | 7/10 (70%) |

All spikes, drops, the sensor swap, the leak and the shutdown are found. The slow drift is missed (see below).
Two of the 15 intervals overlap no injected fault.

**Tiers and arbiter (mock):** 3 tier-1 intervals go straight through. Of the 12 arbitrated, the mock
demotes 4 single-sensor spikes to manual review and promotes none, leaving 5 tier-2 and 3 tier-3. Mock
stability is 10/10 by construction, so it says nothing about a real model.

**Forecasting, 24 h-ahead return flow** (56 daily folds, refit weekly on a fixed 365-day window):

| Model | sMAPE | MASE (vs 24 h seasonal naive) |
|---|---:|---:|
| Direct LightGBM | 2.79% | 0.610 |
| Seasonal naive, 24 h | 3.98% | 0.875 |
| Seasonal naive, 168 h | 4.66% | 1.026 |

The synthetic flow is smoother than real telemetry, so these errors are lower than the private 8.31% and
are not comparable to it. Full output: [`results/eval_results.md`](results/eval_results.md).

![Synthetic series with injected faults and detected tiers](docs/figures/overview.png)

<p align="center"><img src="docs/figures/arbiter_panel.png" width="70%" alt="Arbiter input panel for one candidate interval"></p>

![Forecast vs actual, last week of the backtest](docs/figures/forecast_week.png)

## Design decisions and trade-offs

- **Remove seasonality before looking.** Heating telemetry is dominated by daily, weekly and yearly
  cycles. A linear detrend (the paper's protocol) leaves all of them in, and the visual detector then mostly
  "finds" winter. Daily and weekly cycles are removed with robust MSTL. The yearly cycle is removed with a
  three-harmonic fit, because with only two or three years of data an STL yearly smoother has two or three
  points per hour-of-year and fits them, faults included, almost exactly.
- **Slice, then scale locally.** Six-month slices with a three-month stride are each scaled to [0, 1] on
  their own, so a summer anomaly isn't flattened by winter's range.
- **112-hour windows.** With the paper's 224 h window each image patch covers 16 hours and short events
  disappear inside a patch. At 112 h a patch is 8 hours.
- **2-of-3 channel agreement.** A single channel's visual flags are noisy. Requiring two channels keeps the
  events that show up in the system, not just in one plot. Physically impossible single-sensor faults are
  still caught by the physics checks.
- **The arbiter is an arbiter, not an explainer.** It sees only ambiguous intervals (tiers 2 and 3) and
  answers enum fields plus one visible-evidence clause. Tier 1 is never sent: a language model should not
  overrule two independent detectors. Any parse failure or API error becomes "unclear", which the re-tiering
  rules never act on.
- **Direct, not recursive, forecasting.** One model per horizon step avoids compounding errors over 24 steps.
  It costs 24 models per refit, which is cheap with small gradient-boosted trees.
- **Mock arbiter by default.** The pipeline must run end to end without a key or network. The mock is a
  transparent rule on the same numeric facts the real model sees. Its consistency numbers test the plumbing,
  not a vision-language model, and the results file says so.

### What didn't work

- **The faithful paper replication** found only 27% of the pseudo-labelled events on the real data. Treating
  that as a diagnosis rather than a tuning problem led to deseasoning, slicing and shorter windows, in that order.
- **The first full arbiter run looked like noise.** The consistency lift was flat. The stability rerun
  showed why: most of those calls had hit rate limits and silently fallen back to "unclear", which diluted
  every rate. Backoff, request throttling and a model tier with a higher quota fixed it. The lesson was to
  make failures visible in the report rather than trust a safe default.
- **F1 against pseudo-labels was the wrong metric.** A multi-week shutdown was clearly visible and
  physically impossible, but it counted as a false positive because the statistical labeller (comparing
  each week with itself) could not see it. That case led to evaluating by corroboration instead.
- **The arbiter does not improve recall.** It only re-ranks what Stage 1 found, so it changes confidence,
  not coverage.
- **Look-ahead in the original forecasting backtest.** Outlier imputation was fitted on the full series
  before the folds were cut, so the 8.31% may be slightly optimistic. This rewrite fits the cleaning inside
  each training window.
- **While building this showcase:**
  - A plain (non-robust) MSTL leaked each spike into the weekly component, leaving smaller "ghost" copies
    of it at the same hour of every other week. Robust fitting removes them (`tests/test_preprocessing.py`),
    at about 35 s per channel instead of 5.
  - Cleaning removes rows, so row numbers stop being hours. Deseasoning by row put the daily cycle half a
    period out of phase after a 12-hour dropout and produced two false positives. The decomposition now
    runs on a regular hourly grid; precision on the synthetic run went from 13/17 to 13/15.
  - A review with hand-written mutants found that 30 of 35 deliberate bugs slipped past the first test suite
    (for example, removing the yearly fit entirely). The tests were rewritten until every one of them failed.
  - The slow sensor **drift** is still missed: a 5 °C ramp over ten days looks much like trend after
    deseasoning, a known blind spot of residual-based detectors.

## What's not included

This is a cleaned-up showcase of a private system. Project code and the real data are omitted under
confidentiality.
The real dataset came from a district heating operator with permission for research use only, so it is not
published here, and neither is any slice or plot of it. The project reports, notebooks, model outputs and
team materials are omitted too.
The forecasting code here is a fresh implementation, not the original team notebook. All data in this
repository is synthetic (`data/synthetic/README.md`), and the figures are regenerated from it.

## Links

- Portfolio: PORTFOLIO_URL
- LinkedIn: https://www.linkedin.com/in/stanislav-kim-ai/

License: MIT (see `LICENSE`).
