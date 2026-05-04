import os
import numpy as np
import pandas as pd

SPY_PATH = 'SPY_20y.csv'
START_DATE = '2020-01-01'
THRESHOLDS = [-0.03, -0.05, -0.075, -0.10]
LOOKBACKS = [21, 63, 126]
AFTERSHOCK_CUTOFF = 10  # remove days with age_since_last_event <= 10
AGE_BINS = [10, 21, 42, 63, 126, 252, 10_000]
AGE_LABELS = ['11-21','22-42','43-63','64-126','127-252','253+']
RET_BINS = [-np.inf, -0.03, 0.03, 0.08, np.inf]
RET_LABELS = ['bad_return(<-3%)','flat(-3%~+3%)','mild_up(+3%~+8%)','strong_up(>+8%)']
VOL_LABELS = ['low_vol','mid_vol','high_vol']


def load_price(path):
    df = pd.read_csv(path)
    date_col = 'Date' if 'Date' in df.columns else 'date'
    close_col = 'Adj Close' if 'Adj Close' in df.columns else 'Close'
    df = df[[date_col, close_col]].copy()
    df.columns = ['date', 'close']
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').drop_duplicates('date').reset_index(drop=True)
    df['ret'] = df['close'].pct_change()
    return df


def add_lagged_features(df, lookbacks=LOOKBACKS):
    out = df.copy()
    for w in lookbacks:
        out[f'ret_{w}_lag'] = out['close'].shift(1) / out['close'].shift(1 + w) - 1
        out[f'rv_{w}_lag'] = out['ret'].shift(1).rolling(w).std() * np.sqrt(252)
    return out


def add_drawdown_events(df, threshold):
    out = df.copy()
    out['peak'] = out['close'].cummax()
    out['drawdown'] = out['close'] / out['peak'] - 1
    out['event'] = (out['drawdown'].le(threshold) & out['drawdown'].shift(1).gt(threshold)).astype(int)
    out.loc[out.index[0], 'event'] = 0

    ages = []
    age = 0
    for ev in out['event'].fillna(0).astype(int).values:
        ages.append(age)
        if ev == 1:
            age = 0
        else:
            age += 1
    out['age_since_last_event'] = ages
    out['age_bucket_post_aftershock'] = pd.cut(out['age_since_last_event'], AGE_BINS, labels=AGE_LABELS)
    return out


def add_buckets(df, start_date, lookbacks=LOOKBACKS):
    out = df.copy()
    sample_mask = out['date'].ge(pd.to_datetime(start_date))
    for w in lookbacks:
        out[f'ret_bucket_{w}'] = pd.cut(out[f'ret_{w}_lag'], RET_BINS, labels=RET_LABELS)
        q1, q2 = out.loc[sample_mask, f'rv_{w}_lag'].quantile([1/3, 2/3])
        out[f'vol_bucket_{w}'] = pd.cut(out[f'rv_{w}_lag'], [-np.inf, q1, q2, np.inf], labels=VOL_LABELS)
    return out


def summarize_hazard(df, group_cols, min_days=20):
    d = df.dropna(subset=group_cols).copy()
    if d.empty:
        return pd.DataFrame()
    prior = d['event'].sum() / len(d) if len(d) else np.nan
    res = d.groupby(group_cols, observed=True)['event'].agg(days_at_risk='count', crash_events='sum').reset_index()
    res['hazard'] = res['crash_events'] / res['days_at_risk']
    res['post_aftershock_prior'] = prior
    res['lift_vs_post_aftershock_prior'] = res['hazard'] / prior if prior > 0 else np.nan
    res = res[res['days_at_risk'] >= min_days].copy()
    return res.sort_values(['hazard','days_at_risk'], ascending=[False, False])


def spell_lengths_after_cutoff(df, start_date, cutoff=AFTERSHOCK_CUTOFF):
    """
    Build event-to-event waiting times in the post-start sample.
    For each interval between event entries, subtract cutoff days.
    This measures residual calm survival beyond aftershock period.
    """
    d = df[df['date'].ge(pd.to_datetime(start_date))].copy().reset_index(drop=True)
    event_idx = np.flatnonzero(d['event'].to_numpy() == 1)
    if len(event_idx) < 2:
        return np.array([], dtype=float)
    waits = np.diff(event_idx).astype(float)
    residual = waits - cutoff
    residual = residual[residual > 0]
    return residual


def geometric_diagnostics(residual_waits):
    """
    Discrete geometric memoryless benchmark:
    mean = 1/p, var = (1-p)/p^2, dispersion ratio var/mean = (1-p)/p.
    Estimate p = 1/mean. Also report CV and simple tail exceedance comparisons.
    """
    if len(residual_waits) < 3:
        return pd.DataFrame([{'n_spells': len(residual_waits)}])
    m = residual_waits.mean()
    v = residual_waits.var(ddof=1)
    p = 1 / m if m > 0 else np.nan
    geom_var = (1 - p) / (p ** 2) if p and p > 0 else np.nan
    return pd.DataFrame([{
        'n_spells': len(residual_waits),
        'mean_residual_wait': m,
        'median_residual_wait': np.median(residual_waits),
        'std_residual_wait': residual_waits.std(ddof=1),
        'cv': residual_waits.std(ddof=1) / m if m > 0 else np.nan,
        'var_over_mean': v / m if m > 0 else np.nan,
        'p_hat_geom': p,
        'geom_expected_var_over_mean': geom_var / m if m > 0 else np.nan,
        'tail_gt_63_obs': (residual_waits > 63).mean(),
        'tail_gt_63_geom': (1 - p) ** 63 if p and p > 0 else np.nan,
        'tail_gt_126_obs': (residual_waits > 126).mean(),
        'tail_gt_126_geom': (1 - p) ** 126 if p and p > 0 else np.nan,
    }])


def run_analysis(path=SPY_PATH, start_date=START_DATE):
    base = add_lagged_features(load_price(path))
    outputs = {}
    for th in THRESHOLDS:
        d0 = add_drawdown_events(base, th)
        d0 = add_buckets(d0, start_date)
        full = d0[d0['date'].ge(pd.to_datetime(start_date))].copy()
        post = full[full['age_since_last_event'] > AFTERSHOCK_CUTOFF].copy()
        post['year'] = post['date'].dt.year
        key = f'{abs(th)*100:.1f}%'
        outputs[key] = {
            'full_prior': full['event'].sum() / len(full),
            'post_prior': post['event'].sum() / len(post) if len(post) else np.nan,
            'removed_days': len(full) - len(post),
            'remaining_days': len(post),
            'remaining_events': int(post['event'].sum()),
            'year_post_aftershock': summarize_hazard(post, ['year'], min_days=1),
            'age_post_aftershock': summarize_hazard(post, ['age_bucket_post_aftershock'], min_days=10),
            'geometric_residual_diagnostics': geometric_diagnostics(spell_lengths_after_cutoff(d0, start_date)),
        }
        for w in LOOKBACKS:
            outputs[key][f'ret_vol_{w}_post_aftershock'] = summarize_hazard(
                post, [f'ret_bucket_{w}', f'vol_bucket_{w}'], min_days=20
            )
            outputs[key][f'age_ret_vol_{w}_post_aftershock'] = summarize_hazard(
                post, ['age_bucket_post_aftershock', f'ret_bucket_{w}', f'vol_bucket_{w}'], min_days=20
            )
    return outputs


def print_table(title, df, n=30):
    print('\n' + '=' * 100)
    print(title)
    print('=' * 100)
    if isinstance(df, pd.DataFrame) and not df.empty:
        print(df.head(n).to_string(index=False))
    else:
        print('(empty)')


if __name__ == '__main__':
    if not os.path.exists(SPY_PATH):
        raise FileNotFoundError(f'Cannot find {SPY_PATH}. Put this script beside SPY_20y.csv or edit SPY_PATH.')
    results = run_analysis(SPY_PATH, START_DATE)
    for threshold_name, tables in results.items():
        print('\n\n' + '#' * 110)
        print(f'CRASH THRESHOLD: drawdown entry <= -{threshold_name}; sample >= {START_DATE}; aftershock removed: age <= {AFTERSHOCK_CUTOFF}')
        print('#' * 110)
        print(f"Full-sample prior hazard:        {tables['full_prior']:.6f}")
        print(f"Post-aftershock prior hazard:   {tables['post_prior']:.6f}")
        print(f"Removed days: {tables['removed_days']} | Remaining days: {tables['remaining_days']} | Remaining events: {tables['remaining_events']}")
        print_table('YEARLY HAZARD AFTER REMOVING 0-10 DAY AFTERSHOCK WINDOW', tables['year_post_aftershock'], n=20)
        print_table('HAZARD BY AGE AFTER REMOVING 0-10 DAY AFTERSHOCK WINDOW', tables['age_post_aftershock'], n=20)
        print_table('GEOMETRIC / POISSON-LIKE DIAGNOSTICS ON RESIDUAL WAITING TIMES', tables['geometric_residual_diagnostics'], n=20)
        for w in LOOKBACKS:
            print_table(f'RETURN x VOL ONLY AFTER AFTERSHOCK REMOVAL: {w}D WINDOW', tables[f'ret_vol_{w}_post_aftershock'], n=20)
            print_table(f'AGE x RETURN x VOL AFTER AFTERSHOCK REMOVAL: {w}D WINDOW', tables[f'age_ret_vol_{w}_post_aftershock'], n=20)
