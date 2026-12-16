# Universal RCA Engine — v0.1

A root-cause analysis tool for business KPIs. Give it a dataset, and it answers:
**"My KPI suddenly changed — what drove it?"**

Dashboards show *what* changed. This engine works out *why* — from the data,
with the maths shown, not guessed.

## What this version does

1. **Loads** a CSV dataset
2. **Auto-detects** the date column, the KPI column (revenue, sales, bookings…)
   and the dimension columns (region, channel, category…)
3. **Splits** the timeline into a baseline period and a current period
4. **Detects** whether the KPI really moved, or whether it is normal variation
5. **Runs root-cause analysis** on the segments to find what drove the change

## How to run

Requirements: Python 3 with pandas (`pip install pandas`).

```bash
python rca_engine.py your_data.csv
```

Your data needs at least: a date column, one numeric KPI column, and one
dimension column to slice by. If there is no date column, the engine stops
and says so rather than guessing.

## Current limitations of v0.1

- Segment ranking is basic — no contribution-weighted driver ranking
- No human-in-the-loop system — it never asks the analyst for business context
- No validation of human answers against the data
- No report section and no recommended actions — output is console prints only
- No correlation checks
- No domain detection or domain-aware questioning
- CSV input only, loaded fully into memory

## Design principle

**Maths decides. Humans supply missing context. AI only helps with language.**

Detection is deterministic arithmetic — the same data always gives the same
verdict. Nothing is invented: if the data cannot support a conclusion, the
engine says so instead of guessing.

## Authorship

Designed by Aman Siddiqui — the problem framing, system design, rules and
validation logic are mine; the code was built with AI assistance and verified
by me against real datasets. I am a physiotherapist transitioning into data
analytics, and this project is my flagship build: the same discipline as
clinical assessment — measure first, conclude later, verify before trusting.
