# Project Context

This project studies SPY crash/drawdown hazard using survival analysis.

Core idea:
- Define crash-entry events by drawdown threshold: -3%, -5%, -7.5%, -10%.
- Build non-overlapping calm spells.
- Remove 0-10 day aftershock window to separate short-term clustering from baseline hazard.
- Estimate whether remaining process is geometric / Poisson-like.
- Build a real-time hazard signal using only lagged return and realized volatility buckets.

Do not use:
- VIX as a primary feature
- Moving averages as primary feature
- look-ahead bias
- dynamic sizing
- overly complex feature engineering

Preferred style:
- standalone Python scripts
- clear console output
- year-by-year breakdown
- no hidden dependency on prior outputs
- pandas/numpy/sklearn only unless necessary