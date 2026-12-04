# Hotel Search Ranking: Position Effects, Choice Drivers and Ranking Policy

[![CI](https://github.com/janeruxi1/Hotel-Search-Ranking/actions/workflows/ci.yml/badge.svg)](https://github.com/janeruxi1/Hotel-Search-Ranking/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![Live demo](https://img.shields.io/badge/Streamlit-Live%20demo-FF4B4B?logo=streamlit)](https://janeruxi1-hotel-search-ranking.streamlit.app/)

**[Decision memo](reports/decision_memo.md)** · **[Live demo](https://janeruxi1-hotel-search-ranking.streamlit.app/)** · **[Full results](docs/results.md)** · **[Notebooks](notebooks/)**

The ranking team wants to put cheaper hotels first. Before spending a test slot on it: how much does a top
position really matter, what makes people book, and which ranking deserves the A/B test? Top positions get
far more clicks, but Expedia already puts its best hotels there, so this project uses Expedia's own
**randomly ordered searches** (9,917,530 impressions from 399,344 searches, 30% in random order) to
separate the slot from the hotel. CI checks every number below against the recorded results.

## Key results

- **A naive reading overstates the top slot about 3.4 times.** Position 1 gets 16.8× the clicks of
  position 30 in Expedia's ranking but 4.9× in random order (95% interval for the overstatement 3.2–3.7).
- **Don't test "cheapest first".** Offline it loses to a plain reviews-first sort on bookings and on booking
  value (−24%). A blend of two model rankings beats reviews first on both (15.14 bookings per 100 searches,
  $47.04 per search) and joins reviews first as the test's candidates.
- **The test is sized by the guardrail, not the lift:** 616,042 clicked searches per arm to protect booking
  value within 2%, against 114,487 to detect the booking lift.
- **A learned ranker ranks better but books less.** LambdaMART with 31 features beats the choice model on
  NDCG, yet the booking model rates it lower, so it is a candidate fourth arm, not a replacement.

![Each ranking's expected bookings and booking value](reports/figures/00_readme_hero.png)

*Expected bookings and booking value per search for each ranking, scored on 23,165 held-out random-order
searches by a booking model fitted on the others; the line is the blends of the two model rankings. Points
up and to the right of reviews first beat it on both. Drawn from the recorded results by `scripts/make_readme_figure.py`.*

## How it works

| Step | Method | Where |
|---|---|---|
| Audit (SQL) | DuckDB SQL on the 9.9M-row file: one row per search, reserved slots, price-sorted searches, random-arm balance; each query tested against pandas | [01](notebooks/01_audit.ipynb) · [`sql/`](sql/) |
| Position effects | Click and booking curves by position, ranked vs randomized traffic, with and without hotel attributes | [02](notebooks/02_position_effects.ipynb) |
| What drives choice | Conditional logit on random-order searches; position, promotion, stars and reviews priced in dollars | [03](notebooks/03_choice_model.ipynb) |
| Which ranking | Rankings scored offline by the choice model against a [decision rule](reports/decision_rule.md) committed first; guardrails; cross-fitting | [04](notebooks/04_policy_evaluation.ipynb) |
| Size the test | Power for bookings and for a booking-value guardrail; offline lift discounted | [05](notebooks/05_ab_test_design.ipynb) |
| Learning to rank | LightGBM LambdaMART, NDCG@38 with a position-bias correction, paired bootstrap | [06](notebooks/06_learning_to_rank.ipynb) |

![Clicks and bookings by position, ranked vs random order](reports/figures/02_position_effects.png)

*Why the naive reading overstates the top slot: blue is Expedia's ranking, where better hotels sit higher;
orange is randomly ordered searches, where position is the only difference. The gap is the part of the top
slots' advantage that belongs to the hotels (about 3.4× at position 30).*

## Live demo

[![The live demo](reports/figures/00_demo_screenshot.png)](https://janeruxi1-hotel-search-ranking.streamlit.app/)

*A still of the [live demo](https://janeruxi1-hotel-search-ranking.streamlit.app/). The app sleeps after a few idle days; if it does, click "Yes, get this app back up" and it is ready in about a minute.*

## Data

Expedia's hotel-search logs released for the ICDM 2013 Kaggle competition (November 2012 – June 2013).
Real data, not simulated; they belong to Expedia and are not redistributed (see
[`data/raw/README.md`](data/raw/README.md)). Without them, every notebook runs on a synthetic table with
the same columns, which is what CI does.

## Limits

- Only searches with at least one click are in the release, and booking rates differ by arm, so booking
  comparisons stay within an arm.
- Price was never randomized, so price sensitivity may be understated and the dollar values are upper bounds.
- The offline gains assume a better top of the page makes a booking more likely; the direct check of that
  is inconclusive, which is why the answer is a test, not a launch.

<details>
<summary><b>Run it</b></summary>

```bash
pip install -r requirements.txt
python scripts/prepare_data.py                 # needs data/raw/train.csv, see data/raw/README.md
python scripts/build_notebooks.py --execute    # runs 01-06 on the real data, writes reports/metrics
pytest                                         # unit tests, notebook sync, demo, doc numbers vs records
streamlit run app/streamlit_app.py             # the demo; reads only reports/metrics
```

`HOTELRANK_SYNTHETIC=1 python notebooks/01_audit.py` runs without the data; synthetic runs never
overwrite `reports/metrics/`.

</details>

<details>
<summary><b>Repository layout</b></summary>

```
reports/decision_memo.md     the recommendation, under the pre-declared rule
reports/decision_rule.md     the rule, committed before phase 4 ran
reports/metrics/*.json       every result (aggregates only); docs/results.md = full results
notebooks/0N_*.py / .ipynb   one notebook per phase; .py is the source, .ipynb is executed on real data
sql/                         DuckDB SQL for the audit and the analysis sample
src/hotelrank/               audit, position effects, choice model, policy evaluation, learning to rank, sizing
app/streamlit_app.py         the live demo
tests/                       unit tests, notebook sync, demo smoke tests, doc numbers vs records
```

[Project plan](PROJECT_PLAN.md) · [Scenario brief](reports/scenario_brief.md) · [Metric framework](reports/metrics_framework.md)

</details>

**Related:** [A/B testing on real experiments](https://github.com/janeruxi1/ab-testing-real-experiments) ·
[Ride-hailing driver pay](https://github.com/janeruxi1/ridehail-driver-pay-optimization) ·
[All projects](https://github.com/janeruxi1)
