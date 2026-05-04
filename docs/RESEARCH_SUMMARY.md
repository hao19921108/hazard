# Research Summary

Findings so far:

1. Raw crash hazard is not Poisson-flat.
   The first 0-10 days after a crash-entry show aftershock clustering.

2. After removing the 0-10 day aftershock window:
   - The -5% crash process becomes close to geometric / Poisson-like.
   - Residual waiting-time CV is near 1.
   - Tail probabilities are close to geometric expectation.

3. Return-volatility state still modulates hazard:
   - Flat return + mid/high volatility often has elevated crash hazard.
   - Strong trend + low volatility is usually not dangerous.
   - Long calm period alone does not imply higher crash risk.

4. Real-time hazard signal:
   - Uses expanding walk-forward estimates.
   - Uses lagged return bucket + lagged realized volatility bucket.
   - No VIX, no MA.
   - Best AUC appears for larger crash thresholds, especially -10%.