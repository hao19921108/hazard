import os
import numpy as np
import pandas as pd

SPY_PATH = 'SPY_20y.csv'
START_DATE = '2020-01-01'
THRESHOLDS = [-0.03, -0.05, -0.075, -0.10]
LOOKBACKS = [21, 63, 126]
AGE_BINS = [-1, 5, 10, 21, 42, 63, 126, 252, 10_000]
AGE_LABELS = ['0-5','6-10','11-21','22-42','43-63','64-126','127-252','253+']
RET_BINS = [-np.inf, -0.03, 0.03, 0.08, np.inf]
RET_LABELS = ['bad_return(<-3%)','flat(-3%~+3%)','mild_up(+3%~+8%)','strong_up(>+8%)']

# realized-vol buckets are estimated from the post-start sample by lookback window.
# This avoids hardcoding absolute vol thresholds that may not scale well across assets.
VOL_LABELS = ['low_vol','mid_vol','high_vol']


def load_price(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_col = 'Date' if 'Date' in df.columns else 'date'
    close_col = 'Adj Close' if 'Adj Close' in df.columns else 'Close'
    df = df[[date_col, close_col]].copy()
    df.columns = ['date', 'close']
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').drop_duplicates('date').reset_index(drop=True)
    df['ret'] = df['close'].pct_change()
    return df


def add_lagged_features(df: pd.DataFrame, lookbacks=LOOKBACKS) -> pd.DataFrame:
    out = df.copy()
    for w in lookbacks:
        # Information available before today's close: use through yesterday.
        out[f'ret_{w}_lag'] = out['close'].shift(1) / out['close'].shift(1 + w) - 1
        out[f'rv_{w}_lag'] = out['ret'].shift(1).rolling(w).std() * np.sqrt(252)
    return out


def add_drawdown_events(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = df.copy()
    out['peak'] = out['close'].cummax()
    out['drawdown'] = out['close'] / out['peak'] - 1
    # Crash-entry event: first crossing into threshold zone, not every day inside drawdown.
    out['event'] = (out['drawdown'].le(threshold) & out['drawdown'].shift(1).gt(threshold)).astype(int)
    # First row cannot be an entry event because prior state is undefined.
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
    out['age_bucket'] = pd.cut(out['age_since_last_event'], AGE_BINS, labels=AGE_LABELS)
    return out


def add_buckets(df: pd.DataFrame, start_date: str, lookbacks=LOOKBACKS) -> pd.DataFrame:
    out = df.copy()
    sample_mask = out['date'].ge(pd.to_datetime(start_date))
    for w in lookbacks:
        out[f'ret_bucket_{w}'] = pd.cut(out[f'ret_{w}_lag'], RET_BINS, labels=RET_LABELS)
        # Quantile buckets estimated only from test sample, but feature value itself is lagged.
        # If you want a strictly expanding quantile version, replace this with historical expanding cutoffs.
        q1, q2 = out.loc[sample_mask, f'rv_{w}_lag'].quantile([1/3, 2/3])
        out[f'vol_bucket_{w}'] = pd.cut(
            out[f'rv_{w}_lag'],
            [-np.inf, q1, q2, np.inf],
            labels=VOL_LABELS
        )
    return out


def summarize_hazard(df: pd.DataFrame, group_cols, min_days=20) -> pd.DataFrame:
    g = df.dropna(subset=group_cols).groupby(group_cols, observed=True)['event']
    res = g.agg(days_at_risk='count', crash_events='sum').reset_index()
    res['hazard'] = res['crash_events'] / res['days_at_risk']
    prior = df['event'].sum() / len(df)
    res['unconditional_hazard'] = prior
    res['lift_vs_prior'] = res['hazard'] / prior if prior > 0 else np.nan
    res = res[res['days_at_risk'] >= min_days].copy()
    return res.sort_values(['hazard','days_at_risk'], ascending=[False, False])


def run_analysis(path=SPY_PATH, start_date=START_DATE):
    df = load_price(path)
    df = add_lagged_features(df)
    outputs = {}

    for th in THRESHOLDS:
        d0 = add_drawdown_events(df, th)
        d0 = add_buckets(d0, start_date)
        d = d0[d0['date'].ge(pd.to_datetime(start_date))].copy()
        d['year'] = d['date'].dt.year
        key = f'{int(abs(th)*1000)/10:g}%'
        outputs[key] = {}

        outputs[key]['year'] = summarize_hazard(d, ['year'], min_days=1)
        outputs[key]['age'] = summarize_hazard(d, ['age_bucket'], min_days=10)

        for w in LOOKBACKS:
            outputs[key][f'age_ret_vol_{w}'] = summarize_hazard(
                d,
                ['age_bucket', f'ret_bucket_{w}', f'vol_bucket_{w}'],
                min_days=20
            )
            outputs[key][f'ret_vol_{w}'] = summarize_hazard(
                d,
                [f'ret_bucket_{w}', f'vol_bucket_{w}'],
                min_days=20
            )
    return outputs


def print_table(title, df, n=30):
    print('\n' + '=' * 90)
    print(title)
    print('=' * 90)
    if df.empty:
        print('(empty after min_days filter)')
    else:
        print(df.head(n).to_string(index=False))


if __name__ == '__main__':
    if not os.path.exists(SPY_PATH):
        raise FileNotFoundError(f'Cannot find {SPY_PATH}. Put this script in the same folder as SPY_20y.csv or edit SPY_PATH.')

    results = run_analysis(SPY_PATH, START_DATE)

    for threshold_name, tables in results.items():
        print('\n\n' + '#' * 100)
        print(f'CRASH THRESHOLD: drawdown entry <= -{threshold_name}, sample >= {START_DATE}')
        print('#' * 100)
        print_table('YEARLY HAZARD', tables['year'], n=20)
        print_table('HAZARD BY CALM AGE', tables['age'], n=20)
        for w in LOOKBACKS:
            print_table(f'TOP CONDITIONAL HAZARD: AGE x {w}D RETURN BUCKET x {w}D REALIZED VOL BUCKET', tables[f'age_ret_vol_{w}'], n=20)
            print_table(f'RETURN x VOL ONLY: {w}D WINDOW', tables[f'ret_vol_{w}'], n=20)
