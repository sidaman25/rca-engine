# Universal RCA Engine — v2

A root-cause analysis tool for business KPIs. Give it a dataset, and it answers:
**"My KPI suddenly changed — what drove it?"**

Dashboards show *what* changed. This engine works out *why* — from the data,
with the maths shown, not guessed. And it does not blindly trust the human
either: context the analyst provides is cross-checked against the data before
it is allowed to influence the recommendations.

## What it does

1. **Loads** a CSV dataset (Excel also works if `openpyxl` is installed)
2. **Auto-detects** the date column, the KPI column (revenue, sales, bookings…)
   and the dimension columns (region, channel, category…). If there is no date
   column, it stops and says so rather than guessing — a snapshot cannot
   explain a change.
3. **Detects the domain** (aviation, retail/e-commerce, healthcare, or generic)
   from the columns and values, so its questions are always asked in that
   domain's language.
4. **Splits** the timeline into a baseline period (first 80% of days) and a
   current period, then **detects** whether the KPI really moved — percentage
   change plus a z-score check against normal daily variation, not just a
   raw percentage.
5. **Finds the drivers** by contribution analysis: each segment's change in
   daily average as a share of the total change, so a big segment with a
   modest move correctly outranks a tiny segment with a wild one.
6. **Asks the analyst** for business context the dataset cannot contain
   (human-in-the-loop), then **validates every answer against the data**:
   supported, not supported, or cannot be checked. Only verified answers
   reach the recommended actions; uncheckable claims are labelled human-only
   and ranked below every data-backed finding.
7. **Checks correlations** between the KPI and other numeric columns, baseline
   vs current period — a correlation that appears, disappears or flips is a
   clue, never proof of cause.
8. **Ranks root-cause hypotheses** and writes a report (`rca_report.md`) with
   recommended actions, plus a ranked driver table (`rca_drivers.csv`).

## How to run

Requirements: Python 3 with pandas and NumPy (`pip install pandas numpy`;
add `openpyxl` for Excel files).

```bash
python rca_engine.py --demo          # built-in demo data, planted drop
python rca_engine.py your_data.csv   # your dataset
python rca_engine.py                 # asks for a file path
```

Your data needs at least: a date column, one numeric KPI column, and one
dimension column to slice by. On your own data the engine asks its context
questions interactively in the terminal; press Enter to skip a question.

Demo result (verified): revenue −8.54% (z-score −2.62, flagged as an anomaly),
with the North region explaining 99.8% of the drop and the Online channel
96.6% — the planted story, found by the maths.

## Current limitations

- **In-memory only.** The whole dataset is loaded into pandas. Measured full
  runs: 550k rows in ~1.4s, 50 lakh rows in ~9.6s — practical upper limit is
  roughly 50 lakh to 1 crore rows on a laptop. A hybrid SQL layer (SQLite
  ingest above that threshold, rows pulled back only for correlation) is
  designed but **not yet built**.
- **Correlation is computed on daily totals**, not row-level data. Daily
  aggregation can inflate correlation — measured on a real retail dataset:
  r = 0.50 row-level vs r = 0.94 daily. Treat the correlation output as a
  directional clue only.
- **No web interface yet** — terminal only. No Streamlit front end, no LLM/API
  layer, no continuous/scheduled KPI tracking.
- **Domain detection covers three domains** (aviation, retail/e-commerce,
  healthcare) plus a generic fallback; domain KPI catalogues are not built yet.
- **One KPI at a time**, auto-detected by keyword scoring — on a dataset with
  several plausible KPI columns it may pick a different one than you intended.
- Context questions are fixed templates per domain, not free-form; validation
  can only test claims that map to columns present in the dataset.

## Design rules

1. **Never blindly trust a human answer.** Validate against the data; only
   verified answers reach recommendations.
2. **Questions ask only what the dataset cannot contain.**
3. **Questions belong to the dataset's own domain and dimensions.**

**Maths decides. Humans supply missing context. AI only helps with language.**
Detection, driver ranking and validation are deterministic arithmetic — the
same data always gives the same verdict. Nothing is invented: if the data
cannot support a conclusion, the engine says so instead of guessing.

## Version history

- **v1** (first commit, originally labelled v0.1): the original idea-stage
  version — detection and basic segment ranking only, with no
  human-in-the-loop, validation or report. Kept in git history as the
  original version.
- **v2** (918 lines): full six-step pipeline above — domain detection,
  contribution-weighted drivers, validated human context, correlation
  checks, ranked hypotheses and written report.

## Authorship

Designed by Aman Siddiqui — the problem framing, system design, rules and
validation logic are mine; the code was built with AI assistance and verified
by me against real datasets. I am a physiotherapist transitioning into data
analytics, and this project is my flagship build: the same discipline as
clinical assessment — measure first, conclude later, verify before trusting.
