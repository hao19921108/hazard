# Tasks for Codex

1. Refactor scripts into reusable functions:
   - load_price_data()
   - compute_drawdown_events()
   - build_survival_panel()
   - estimate_hazard_table()
   - walkforward_hazard_signal()
   - evaluate_forward_drawdown()

2. Add command-line arguments:
   - --ticker SPY
   - --start-date 2020-01-01
   - --threshold -0.05
   - --lookback 21 63 126
   - --aftershock-days 10

3. Add output files:
   - CSV tables
   - summary TXT
   - optional PNG charts

4. Add tests:
   - no look-ahead bias
   - event dates are based only on current/past data
   - aftershock filter correctly removes age <= 10
   - expanding walk-forward does not use future observations

5. Create a clean README with:
   - project goal
   - method
   - how to run
   - interpretation of output