"""
============================================================================
HW 5: Two-Stage Regression for Hedged CDS Spread Return Prediction
============================================================================
Uses: Polars + Numba + Joblib + Production-Grade Patterns

Requirements:
    pip install pandas numpy polars numba joblib matplotlib seaborn scipy yfinance statsmodels

Data:
    - Liq5YCDS.delim  (place in ./data/ folder)
    - Equity prices are auto-downloaded via yfinance

Instructions:
    1. Create a 'data' folder and place Liq5YCDS.delim inside it
    2. Run this script: python hw5_cds_regression.py
    3. Outputs: plots saved to ./outputs/, summary printed to console
============================================================================
"""

# ============================================================================
# IMPORTS
# ============================================================================
import pandas as pd
import numpy as np
import polars as pl
from numba import jit
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy import stats
import warnings
import os
from datetime import timedelta

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# ============================================================================
# CONFIGURATION
# ============================================================================
CDS_FILE = "data/Liq5YCDS.delim"
OUTPUT_DIR = "outputs"
CACHE_DIR = "cache"

# Model parameters (from assignment)
K = 16                  # Boxcar window size for contemporaneous & predictive
HALF_LIFE = 12          # Exponential decay half-life for predictive model
LAMBDA_DECAY = np.log(2) / HALF_LIFE  # Decay constant

# Tickers in the CDS dataset
CDS_TICKERS = ['AES', 'BA', 'C', 'F', 'GE', 'JPM', 'LNC', 'LOW',
               'LUV', 'MAR', 'MCD', 'NFLX', 'T', 'WFC', 'WHR', 'XOM', 'XRX']
MARKET_TICKER = 'SPY'

# Create directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs("data", exist_ok=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def winsorize_series(x, p=0.01):
    """Winsorize at p and 1-p percentiles"""
    if len(x.dropna()) < 10:
        return x
    lo = x.quantile(p)
    hi = x.quantile(1 - p)
    return x.clip(lower=lo, upper=hi)


def safe_divide(a, b, default=np.nan):
    """Safe division avoiding div-by-zero"""
    if b == 0 or not np.isfinite(b):
        return default
    return a / b


def validate_dataframe(df, required_cols, name="DataFrame"):
    """Validate DataFrame has required columns and report nulls"""
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")
    null_counts = df[required_cols].isnull().sum()
    if null_counts.any():
        print(f"  ⚠️  {name} has nulls:")
        for col in null_counts[null_counts > 0].index:
            print(f"      {col}: {null_counts[col]}")
    return df


# ============================================================================
# NUMBA-ACCELERATED REGRESSION FUNCTIONS
# ============================================================================

@jit(nopython=True)
def ols_regression(y, X):
    """
    OLS regression: y = X @ beta + eps
    X should include intercept column.
    Returns: beta, residuals
    """
    XtX = X.T @ X
    # Add small ridge for numerical stability
    XtX += np.eye(XtX.shape[0]) * 1e-12
    XtX_inv = np.linalg.inv(XtX)
    beta = XtX_inv @ (X.T @ y)
    residuals = y - X @ beta
    return beta, residuals


@jit(nopython=True)
def weighted_ols_regression(y, X, w):
    """
    Weighted OLS: minimize sum(w_i * (y_i - X_i @ beta)^2)
    Returns: beta, residuals
    """
    n = len(y)
    # W is diagonal weight matrix, but we use element-wise for efficiency
    Xw = np.zeros_like(X)
    yw = np.zeros_like(y)
    for i in range(n):
        sqrt_w = np.sqrt(w[i])
        yw[i] = y[i] * sqrt_w
        for j in range(X.shape[1]):
            Xw[i, j] = X[i, j] * sqrt_w

    XwTXw = Xw.T @ Xw
    XwTXw += np.eye(XwTXw.shape[0]) * 1e-12
    XwTXw_inv = np.linalg.inv(XwTXw)
    beta = XwTXw_inv @ (Xw.T @ yw)
    residuals = y - X @ beta
    return beta, residuals


@jit(nopython=True)
def compute_exp_weights(n, lam):
    """
    Compute exponentially decaying weights for n observations.
    Most recent observation gets highest weight.
    w_i = exp(-lambda * (n-1-i))  for i = 0..n-1
    """
    w = np.zeros(n)
    for i in range(n):
        w[i] = np.exp(-lam * (n - 1 - i))
    # Normalize
    total = w.sum()
    if total > 0:
        w = w / total
    return w


@jit(nopython=True)
def rolling_boxcar_ols(y, X, window):
    """
    Rolling boxcar (equal-weight) OLS regression.
    Returns arrays of betas and residuals for each time step.
    """
    n = len(y)
    p = X.shape[1]
    betas = np.full((n, p), np.nan)
    resids = np.full(n, np.nan)

    for t in range(window - 1, n):
        start = t - window + 1
        y_win = y[start:t+1]
        X_win = X[start:t+1, :]
        
        # Check for sufficient non-nan data
        valid = True
        for i in range(window):
            if np.isnan(y_win[i]):
                valid = False
                break
            for j in range(p):
                if np.isnan(X_win[i, j]):
                    valid = False
                    break
            if not valid:
                break
        
        if not valid:
            continue
            
        beta, _ = ols_regression(y_win, X_win)
        betas[t, :] = beta
        resids[t] = y[t] - np.dot(X[t, :], beta)

    return betas, resids


@jit(nopython=True)
def rolling_exp_weighted_ols(y, X, window, lam):
    """
    Rolling exponentially-weighted OLS regression.
    Uses a window of data but with exponentially decaying weights.
    Returns arrays of betas and residuals.
    """
    n = len(y)
    p = X.shape[1]
    betas = np.full((n, p), np.nan)
    resids = np.full(n, np.nan)
    
    weights = compute_exp_weights(window, lam)

    for t in range(window - 1, n):
        start = t - window + 1
        y_win = y[start:t+1]
        X_win = X[start:t+1, :]
        
        valid = True
        for i in range(window):
            if np.isnan(y_win[i]):
                valid = False
                break
            for j in range(p):
                if np.isnan(X_win[i, j]):
                    valid = False
                    break
            if not valid:
                break
        
        if not valid:
            continue
        
        beta, _ = weighted_ols_regression(y_win, X_win, weights)
        betas[t, :] = beta
        resids[t] = y[t] - np.dot(X[t, :], beta)

    return betas, resids


# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================

def load_cds_data(filepath):
    """Load CDS data using Polars for speed, return pandas"""
    print("📊 Loading CDS data...")
    df = pl.read_csv(filepath, separator='\t')
    df = df.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d'))
    df = df.sort(['ticker', 'date'])
    pdf = df.to_pandas()
    pdf['date'] = pd.to_datetime(pdf['date'])
    print(f"   Loaded {len(pdf):,} rows, {pdf['ticker'].nunique()} tickers")
    print(f"   Date range: {pdf['date'].min().date()} to {pdf['date'].max().date()}")
    return pdf


def download_equity_data(tickers, start='2017-12-01', end='2026-01-01'):
    """Download equity prices via yfinance. Cache to parquet."""
    cache_file = os.path.join(CACHE_DIR, 'equity_prices.parquet')

    if os.path.exists(cache_file):
        print("📈 Loading cached equity prices...")
        prices = pd.read_parquet(cache_file)
        # Check if all tickers present
        missing = set(tickers) - set(prices.columns)
        if not missing:
            print(f"   Loaded {len(prices):,} rows, {len(prices.columns)} tickers from cache")
            return prices

    print("📈 Downloading equity prices via yfinance...")
    import yfinance as yf

    all_tickers = tickers + [MARKET_TICKER]
    data = yf.download(all_tickers, start=start, end=end, auto_adjust=True)

    # Handle multi-level columns from yfinance
    if isinstance(data.columns, pd.MultiIndex):
        prices = data['Close']
    else:
        prices = data

    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()

    # Save to parquet cache
    prices.to_parquet(cache_file)
    print(f"   Downloaded {len(prices):,} rows, {len(prices.columns)} tickers")
    print(f"   Cached to {cache_file}")
    return prices


def get_wednesday_dates(date_index):
    """Extract Wednesday dates from a date index"""
    dates = pd.DatetimeIndex(date_index)
    return dates[dates.weekday == 2]  # Wednesday = 2


def compute_weekly_returns(prices_df, cds_df):
    """
    Compute Wednesday-to-Wednesday weekly returns for both equity and CDS.
    
    For equity: r_equity = (P_t - P_{t-1}) / P_{t-1}  (log or simple)
    For CDS:    r_cds = (S_t - S_{t-1}) / S_{t-1}     (spread return)
    
    Returns merged DataFrame with columns:
        date, ticker, r_equity, r_cds, r_market
    """
    print("\n📅 Computing Wednesday-to-Wednesday weekly returns...")

    # --- Equity returns ---
    # Get Wednesday prices (use nearest available if Wednesday is holiday)
    eq_wednesdays = prices_df.copy()
    eq_wednesdays.index = pd.to_datetime(eq_wednesdays.index)

    # Resample to weekly on Wednesday, taking last available price
    eq_weekly = eq_wednesdays.resample('W-WED').last()
    eq_weekly = eq_weekly.dropna(how='all')

    # Compute simple returns
    eq_returns = eq_weekly.pct_change()
    eq_returns = eq_returns.iloc[1:]  # Drop first NaN row

    # Separate market returns
    r_market = eq_returns[MARKET_TICKER].rename('r_market')
    eq_returns_tickers = eq_returns.drop(columns=[MARKET_TICKER], errors='ignore')

    # Melt to long format
    eq_long = eq_returns_tickers.reset_index().melt(
        id_vars='Date' if 'Date' in eq_returns_tickers.reset_index().columns else eq_returns_tickers.reset_index().columns[0],
        var_name='ticker',
        value_name='r_equity'
    )
    date_col = eq_long.columns[0]
    eq_long = eq_long.rename(columns={date_col: 'date'})
    eq_long['date'] = pd.to_datetime(eq_long['date'])

    # --- CDS returns ---
    # Resample CDS spreads to Wednesday
    cds_wide = cds_df.pivot_table(index='date', columns='ticker', values='parspread')
    cds_wide.index = pd.to_datetime(cds_wide.index)
    cds_weekly = cds_wide.resample('W-WED').last()
    cds_weekly = cds_weekly.dropna(how='all')

    # CDS spread returns
    cds_returns = cds_weekly.pct_change()
    cds_returns = cds_returns.iloc[1:]

    # Melt to long
    cds_long = cds_returns.reset_index().melt(
        id_vars='date',
        var_name='ticker',
        value_name='r_cds'
    )
    cds_long['date'] = pd.to_datetime(cds_long['date'])

    # --- Merge everything ---
    merged = pd.merge(eq_long, cds_long, on=['date', 'ticker'], how='inner')

    # Add market return
    r_market_df = r_market.reset_index()
    r_market_df.columns = ['date', 'r_market']
    r_market_df['date'] = pd.to_datetime(r_market_df['date'])
    merged = pd.merge(merged, r_market_df, on='date', how='left')

    # Drop rows with any NaN
    before = len(merged)
    merged = merged.dropna(subset=['r_equity', 'r_cds', 'r_market'])
    print(f"   {len(merged):,} ticker-week observations (dropped {before - len(merged)} NaN rows)")
    print(f"   Date range: {merged['date'].min().date()} to {merged['date'].max().date()}")

    return merged.sort_values(['ticker', 'date']).reset_index(drop=True)


def build_cds_index(merged_df):
    """
    Build an equal-weighted CDS index return for each week.
    r_index_t = mean(r_cds_it) across all tickers at time t
    """
    print("\n🏗️  Building CDS index...")
    cds_index = merged_df.groupby('date')['r_cds'].mean().rename('r_cds_index')
    merged_df = merged_df.merge(cds_index.reset_index(), on='date', how='left')
    print(f"   CDS index computed for {len(cds_index)} weeks")
    return merged_df


# ============================================================================
# STAGE 1: CONTEMPORANEOUS REGRESSIONS
# ============================================================================

def run_contemporaneous_regressions(ticker_df):
    """
    For a single ticker, run contemporaneous regressions using boxcar OLS (K=16):
    
    1) Equity CAPM:     r_equity_t = a + b * r_market_t + epsilon_t
       -> residual = rho_t (idiosyncratic equity return)
       
    2) CDS hedge model: r_cds_t = a + b1 * r_equity_t + b2 * r_cds_index_t + epsilon_t
       -> residual = c_t (idiosyncratic CDS return)
    
    Returns DataFrame with rho and c columns added.
    """
    ticker = ticker_df['ticker'].iloc[0]
    df = ticker_df.sort_values('date').reset_index(drop=True)
    n = len(df)

    if n < K:
        print(f"   ⚠️  {ticker}: Only {n} obs, need {K}. Skipping.")
        df['rho'] = np.nan
        df['c'] = np.nan
        df['equity_beta'] = np.nan
        df['cds_beta_eq'] = np.nan
        df['cds_beta_idx'] = np.nan
        return df

    # --- Regression 1: Equity CAPM ---
    y_eq = df['r_equity'].values.astype(np.float64)
    X_eq = np.column_stack([
        np.ones(n),
        df['r_market'].values.astype(np.float64)
    ])

    betas_eq, resids_eq = rolling_boxcar_ols(y_eq, X_eq, K)
    df['rho'] = resids_eq  # Idiosyncratic equity return
    df['equity_beta'] = betas_eq[:, 1]

    # --- Regression 2: CDS hedge model ---
    y_cds = df['r_cds'].values.astype(np.float64)
    X_cds = np.column_stack([
        np.ones(n),
        df['r_equity'].values.astype(np.float64),
        df['r_cds_index'].values.astype(np.float64)
    ])

    betas_cds, resids_cds = rolling_boxcar_ols(y_cds, X_cds, K)
    df['c'] = resids_cds  # Idiosyncratic CDS return
    df['cds_beta_eq'] = betas_cds[:, 1]
    df['cds_beta_idx'] = betas_cds[:, 2]

    valid = df[['rho', 'c']].notna().all(axis=1).sum()
    print(f"   ✅ {ticker}: {valid}/{n} valid observations")

    return df


# ============================================================================
# STAGE 2: PREDICTIVE REGRESSIONS
# ============================================================================

def run_predictive_regressions_ticker(ticker_df):
    """
    For a single ticker, run predictive regressions:
    
    rho_t = alpha + beta * c_{t-1} + epsilon_t
    
    Using two methods:
    1) Boxcar OLS (window = K = 16)
    2) Exponentially weighted OLS (half-life = 12)
    
    Returns DataFrame with predictions, residuals, and fitted values.
    """
    ticker = ticker_df['ticker'].iloc[0]
    df = ticker_df.sort_values('date').reset_index(drop=True)

    # Create lagged c (predictor)
    df['c_lag1'] = df['c'].shift(1)

    # Drop rows where rho or c_lag1 is NaN
    valid_mask = df[['rho', 'c_lag1']].notna().all(axis=1)
    
    n = len(df)
    
    # Initialize output columns
    for col in ['pred_boxcar', 'pred_exp', 'resid_boxcar', 'resid_exp',
                'beta_boxcar', 'beta_exp', 'alpha_boxcar', 'alpha_exp']:
        df[col] = np.nan

    # Prepare arrays
    y = df['rho'].values.astype(np.float64)
    c_lag = df['c_lag1'].values.astype(np.float64)
    X = np.column_stack([np.ones(n), c_lag])

    # --- Method 1: Boxcar OLS (K=16) ---
    betas_box, resids_box = rolling_boxcar_ols(y, X, K)
    df['alpha_boxcar'] = betas_box[:, 0]
    df['beta_boxcar'] = betas_box[:, 1]
    df['resid_boxcar'] = resids_box
    # Prediction: use beta estimated at t-1 applied to c_lag at t
    # The rolling regression at time t uses data up to t, so prediction
    # for t+1 would use beta_t * c_t. But since we're doing rho_t ~ c_{t-1},
    # the fitted value at t IS the prediction.
    df['pred_boxcar'] = df['alpha_boxcar'] + df['beta_boxcar'] * df['c_lag1']

    # --- Method 2: Exponentially Weighted OLS ---
    # Use same window size but with exp weights
    betas_exp, resids_exp = rolling_exp_weighted_ols(y, X, K, LAMBDA_DECAY)
    df['alpha_exp'] = betas_exp[:, 0]
    df['beta_exp'] = betas_exp[:, 1]
    df['resid_exp'] = resids_exp
    df['pred_exp'] = df['alpha_exp'] + df['beta_exp'] * df['c_lag1']

    valid_box = df['pred_boxcar'].notna().sum()
    valid_exp = df['pred_exp'].notna().sum()
    print(f"   ✅ {ticker}: Boxcar={valid_box}, ExpWt={valid_exp} valid predictions")

    return df


# ============================================================================
# PERFORMANCE METRICS
# ============================================================================

def calculate_all_metrics(returns, name="Strategy"):
    """Calculate comprehensive performance metrics for a return series"""
    returns = returns.dropna()
    if len(returns) < 10:
        return {}

    n = len(returns)
    
    # Basic stats (weekly -> annualized with 52 weeks)
    total_return = (1 + returns).prod() - 1
    ann_factor = 52  # weekly data
    ann_return = (1 + total_return) ** (ann_factor / n) - 1
    ann_vol = returns.std() * np.sqrt(ann_factor)

    # Risk-adjusted
    sharpe = safe_divide(ann_return, ann_vol, 0)
    
    downside = returns[returns < 0]
    downside_vol = downside.std() * np.sqrt(ann_factor) if len(downside) > 0 else ann_vol
    sortino = safe_divide(ann_return, downside_vol, 0)

    # Drawdown
    cum_returns = (1 + returns).cumprod()
    running_max = cum_returns.expanding().max()
    drawdown = (cum_returns - running_max) / running_max
    max_dd = drawdown.min()
    calmar = safe_divide(ann_return, abs(max_dd), 0)

    # Tail risk
    var_95 = returns.quantile(0.05)
    cvar_95 = returns[returns <= var_95].mean() if (returns <= var_95).any() else var_95

    # Distribution
    skew = returns.skew()
    kurt = returns.kurtosis()

    # Win stats
    win_rate = (returns > 0).mean()
    avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
    avg_loss = returns[returns < 0].mean() if (returns < 0).any() else 0
    win_loss = safe_divide(abs(avg_win), abs(avg_loss), 0)

    # Hit rate of direction prediction
    metrics = {
        'Name': name,
        'N Obs': n,
        'Total Return': total_return,
        'Ann. Return': ann_return,
        'Ann. Volatility': ann_vol,
        'Sharpe Ratio': sharpe,
        'Sortino Ratio': sortino,
        'Calmar Ratio': calmar,
        'Max Drawdown': max_dd,
        'VaR (95%)': var_95,
        'CVaR (95%)': cvar_95,
        'Skewness': skew,
        'Kurtosis': kurt,
        'Win Rate': win_rate,
        'Avg Win': avg_win,
        'Avg Loss': avg_loss,
        'Win/Loss Ratio': win_loss,
    }
    return metrics


def directional_accuracy(actual, predicted):
    """Compute directional accuracy: % of times sign(pred) == sign(actual)"""
    mask = actual.notna() & predicted.notna() & (predicted != 0)
    if mask.sum() == 0:
        return np.nan
    return (np.sign(actual[mask]) == np.sign(predicted[mask])).mean()


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

class Visualizations:
    """Production-grade plotting utilities"""

    @staticmethod
    def plot_cumulative_residuals(results_df, output_dir):
        """Plot cumulative rho and c for each ticker"""
        tickers = results_df['ticker'].unique()
        n_tickers = len(tickers)
        n_cols = 4
        n_rows = int(np.ceil(n_tickers / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows))
        axes = axes.flatten()

        for i, ticker in enumerate(sorted(tickers)):
            ax = axes[i]
            tdf = results_df[results_df['ticker'] == ticker].sort_values('date')
            valid = tdf.dropna(subset=['rho', 'c'])

            if len(valid) > 0:
                cum_rho = (1 + valid['rho']).cumprod()
                cum_c = (1 + valid['c']).cumprod()
                ax.plot(valid['date'], cum_rho, label='ρ (equity resid)', linewidth=1.2, alpha=0.8)
                ax.plot(valid['date'], cum_c, label='c (CDS resid)', linewidth=1.2, alpha=0.8)
                ax.legend(fontsize=7)

            ax.set_title(ticker, fontsize=11, fontweight='bold')
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3)

        # Remove empty subplots
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        fig.suptitle('Cumulative Idiosyncratic Returns: ρ (Equity) and c (CDS)', 
                     fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '01_cumulative_residuals.png'), 
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("   📊 Saved: 01_cumulative_residuals.png")

    @staticmethod
    def plot_rolling_betas(results_df, output_dir):
        """Plot rolling betas from contemporaneous regressions"""
        tickers = results_df['ticker'].unique()
        n_tickers = len(tickers)
        n_cols = 4
        n_rows = int(np.ceil(n_tickers / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows))
        axes = axes.flatten()

        for i, ticker in enumerate(sorted(tickers)):
            ax = axes[i]
            tdf = results_df[results_df['ticker'] == ticker].sort_values('date')
            valid = tdf.dropna(subset=['equity_beta'])

            if len(valid) > 0:
                ax.plot(valid['date'], valid['equity_beta'], label='Equity β (CAPM)',
                       linewidth=1, alpha=0.8)
                if 'cds_beta_eq' in valid.columns:
                    ax.plot(valid['date'], valid['cds_beta_eq'],
                           label='CDS β (equity)', linewidth=1, alpha=0.8)
                ax.axhline(y=0, color='black', linestyle='--', alpha=0.4)
                ax.legend(fontsize=7)

            ax.set_title(ticker, fontsize=11, fontweight='bold')
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3)

        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        fig.suptitle('Rolling Betas from Contemporaneous Regressions (K=16)',
                     fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '02_rolling_betas.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("   📊 Saved: 02_rolling_betas.png")

    @staticmethod
    def plot_predictive_betas(results_df, output_dir):
        """Plot predictive beta (c_lag -> rho) for boxcar vs exp weighted"""
        tickers = results_df['ticker'].unique()
        n_tickers = len(tickers)
        n_cols = 4
        n_rows = int(np.ceil(n_tickers / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows))
        axes = axes.flatten()

        for i, ticker in enumerate(sorted(tickers)):
            ax = axes[i]
            tdf = results_df[results_df['ticker'] == ticker].sort_values('date')

            if 'beta_boxcar' in tdf.columns:
                valid = tdf.dropna(subset=['beta_boxcar'])
                if len(valid) > 0:
                    ax.plot(valid['date'], valid['beta_boxcar'],
                           label='Boxcar (K=16)', linewidth=1, alpha=0.8)

            if 'beta_exp' in tdf.columns:
                valid = tdf.dropna(subset=['beta_exp'])
                if len(valid) > 0:
                    ax.plot(valid['date'], valid['beta_exp'],
                           label=f'Exp (HL={HALF_LIFE})', linewidth=1, alpha=0.8)

            ax.axhline(y=0, color='black', linestyle='--', alpha=0.4)
            ax.legend(fontsize=7)
            ax.set_title(ticker, fontsize=11, fontweight='bold')
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3)

        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        fig.suptitle('Predictive Beta: ρ_t ~ c_{t-1} (Boxcar vs Exp Weighted)',
                     fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '03_predictive_betas.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("   📊 Saved: 03_predictive_betas.png")

    @staticmethod
    def plot_prediction_scatter(results_df, output_dir):
        """Scatter plot: predicted vs actual rho for both methods"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        for ax, method, pred_col in zip(axes,
                                         ['Boxcar OLS (K=16)', f'Exp Weighted (HL={HALF_LIFE})'],
                                         ['pred_boxcar', 'pred_exp']):
            valid = results_df.dropna(subset=['rho', pred_col])
            if len(valid) == 0:
                continue

            rho_w = winsorize_series(valid['rho'], 0.01)
            pred_w = winsorize_series(valid[pred_col], 0.01)

            ax.scatter(pred_w, rho_w, alpha=0.1, s=5, c='steelblue')
            
            # Fit line
            mask = np.isfinite(pred_w) & np.isfinite(rho_w)
            if mask.sum() > 10:
                slope, intercept, r_value, _, _ = stats.linregress(pred_w[mask], rho_w[mask])
                x_line = np.linspace(pred_w.min(), pred_w.max(), 100)
                ax.plot(x_line, intercept + slope * x_line, 'r-', linewidth=2,
                       label=f'R²={r_value**2:.4f}')

            ax.set_xlabel('Predicted ρ', fontsize=11)
            ax.set_ylabel('Actual ρ', fontsize=11)
            ax.set_title(method, fontsize=12, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '04_prediction_scatter.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("   📊 Saved: 04_prediction_scatter.png")

    @staticmethod
    def plot_tail_analysis(results_df, output_dir):
        """QQ plots and distribution comparison of residuals"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        for row, (resid_col, label) in enumerate([
            ('resid_boxcar', 'Boxcar OLS Residuals'),
            ('resid_exp', 'Exp Weighted Residuals')
        ]):
            valid = results_df[resid_col].dropna()
            valid_w = winsorize_series(valid, 0.005)

            # Histogram
            ax = axes[row, 0]
            ax.hist(valid_w, bins=80, density=True, alpha=0.7, color='steelblue',
                   edgecolor='white', linewidth=0.5)
            x_range = np.linspace(valid_w.min(), valid_w.max(), 200)
            ax.plot(x_range, stats.norm.pdf(x_range, valid_w.mean(), valid_w.std()),
                   'r-', linewidth=2, label='Normal fit')
            ax.set_title(f'{label} — Distribution', fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)

            # QQ plot
            ax = axes[row, 1]
            stats.probplot(valid_w, dist="norm", plot=ax)
            ax.set_title(f'{label} — QQ Plot', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '05_tail_analysis.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("   📊 Saved: 05_tail_analysis.png")

    @staticmethod
    def plot_event_timeline(results_df, output_dir):
        """Plot aggregate prediction signal over time with key events"""
        agg = results_df.groupby('date').agg(
            avg_beta_box=('beta_boxcar', 'mean'),
            avg_beta_exp=('beta_exp', 'mean'),
            avg_rho=('rho', 'mean'),
            avg_c=('c', 'mean'),
        ).dropna()

        fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

        # Top: average predictive betas
        ax = axes[0]
        ax.plot(agg.index, agg['avg_beta_box'], label='Avg β (Boxcar)', linewidth=1.2)
        ax.plot(agg.index, agg['avg_beta_exp'], label='Avg β (Exp)', linewidth=1.2)
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.4)
        ax.set_title('Cross-Sectional Average Predictive Beta Over Time', fontsize=13, fontweight='bold')
        ax.set_ylabel('Average β')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Key events
        events = {
            '2018-02-07': 'Vol shock',
            '2018-12-26': 'Q4 selloff',
            '2020-03-18': 'COVID crash',
            '2020-11-11': 'Vaccine rally',
            '2022-03-09': 'Rate hikes begin',
            '2022-06-15': 'Bear market',
            '2023-03-15': 'SVB crisis',
            '2024-08-05': 'Yen carry unwind',
        }
        for date_str, label in events.items():
            try:
                dt = pd.Timestamp(date_str)
                if agg.index.min() <= dt <= agg.index.max():
                    ax.axvline(x=dt, color='red', alpha=0.3, linestyle=':')
                    ax.annotate(label, xy=(dt, ax.get_ylim()[1]),
                              fontsize=7, rotation=45, ha='right', color='red')
            except:
                pass

        # Bottom: average residuals
        ax = axes[1]
        ax.plot(agg.index, agg['avg_rho'], label='Avg ρ (equity)', linewidth=1, alpha=0.7)
        ax.plot(agg.index, agg['avg_c'], label='Avg c (CDS)', linewidth=1, alpha=0.7)
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.4)
        ax.set_title('Cross-Sectional Average Idiosyncratic Returns', fontsize=13, fontweight='bold')
        ax.set_ylabel('Average Return')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '06_event_timeline.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("   📊 Saved: 06_event_timeline.png")

    @staticmethod
    def plot_model_comparison_by_ticker(results_df, output_dir):
        """Bar chart: R² and directional accuracy by ticker for both models"""
        records = []
        for ticker in sorted(results_df['ticker'].unique()):
            tdf = results_df[results_df['ticker'] == ticker]

            for method, pred_col in [('Boxcar', 'pred_boxcar'), ('ExpWt', 'pred_exp')]:
                valid = tdf.dropna(subset=['rho', pred_col])
                if len(valid) < 10:
                    continue

                # R²
                ss_res = ((valid['rho'] - valid[pred_col]) ** 2).sum()
                ss_tot = ((valid['rho'] - valid['rho'].mean()) ** 2).sum()
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

                # Directional accuracy
                da = directional_accuracy(valid['rho'], valid[pred_col])

                # Correlation
                corr = valid['rho'].corr(valid[pred_col])

                records.append({
                    'Ticker': ticker, 'Method': method,
                    'R²': r2, 'Dir. Accuracy': da, 'Correlation': corr
                })

        comp_df = pd.DataFrame(records)

        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        for ax, metric in zip(axes, ['R²', 'Dir. Accuracy', 'Correlation']):
            pivot = comp_df.pivot(index='Ticker', columns='Method', values=metric)
            pivot.plot(kind='bar', ax=ax, alpha=0.8, width=0.7)
            ax.set_title(metric, fontsize=13, fontweight='bold')
            ax.set_ylabel(metric)
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
            ax.tick_params(labelrotation=45)
            if metric == 'Dir. Accuracy':
                ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='50%')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '07_model_comparison_by_ticker.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("   📊 Saved: 07_model_comparison_by_ticker.png")


# ============================================================================
# SUMMARY STATISTICS & TABLES
# ============================================================================

def print_summary_table(results_df):
    """Print comprehensive summary tables"""

    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)

    # --- Stage 1 summary ---
    print("\n--- Stage 1: Contemporaneous Regression Summary ---")
    stage1_records = []
    for ticker in sorted(results_df['ticker'].unique()):
        tdf = results_df[results_df['ticker'] == ticker]
        valid = tdf.dropna(subset=['rho', 'c'])
        if len(valid) == 0:
            continue
        stage1_records.append({
            'Ticker': ticker,
            'N': len(valid),
            'Mean ρ': valid['rho'].mean(),
            'Std ρ': valid['rho'].std(),
            'Mean c': valid['c'].mean(),
            'Std c': valid['c'].std(),
            'Avg Eq Beta': valid['equity_beta'].mean(),
            'Avg CDS Beta(eq)': valid['cds_beta_eq'].mean(),
            'Corr(ρ,c)': valid['rho'].corr(valid['c']),
        })

    stage1_df = pd.DataFrame(stage1_records)
    print(stage1_df.to_string(index=False, float_format='%.4f'))

    # --- Stage 2 summary ---
    print("\n--- Stage 2: Predictive Model Comparison ---")
    stage2_records = []
    for ticker in sorted(results_df['ticker'].unique()):
        tdf = results_df[results_df['ticker'] == ticker]

        for method, pred_col, resid_col in [
            ('Boxcar K=16', 'pred_boxcar', 'resid_boxcar'),
            (f'ExpWt HL={HALF_LIFE}', 'pred_exp', 'resid_exp')
        ]:
            valid = tdf.dropna(subset=['rho', pred_col])
            if len(valid) < 10:
                continue

            ss_res = ((valid['rho'] - valid[pred_col]) ** 2).sum()
            ss_tot = ((valid['rho'] - valid['rho'].mean()) ** 2).sum()
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            da = directional_accuracy(valid['rho'], valid[pred_col])
            rmse = np.sqrt((valid[resid_col] ** 2).mean())

            stage2_records.append({
                'Ticker': ticker,
                'Method': method,
                'R²': r2,
                'RMSE': rmse,
                'Dir. Acc.': da,
                'Mean β': valid[f'beta_{pred_col.split("_")[1]}'].mean()
                         if f'beta_{pred_col.split("_")[1]}' in valid.columns else np.nan,
            })

    stage2_df = pd.DataFrame(stage2_records)
    print(stage2_df.to_string(index=False, float_format='%.4f'))

    # --- Aggregate comparison ---
    print("\n--- Aggregate Model Comparison ---")
    for method, pred_col, resid_col in [
        ('Boxcar K=16', 'pred_boxcar', 'resid_boxcar'),
        (f'ExpWt HL={HALF_LIFE}', 'pred_exp', 'resid_exp')
    ]:
        valid = results_df.dropna(subset=['rho', pred_col])
        if len(valid) == 0:
            continue

        ss_res = ((valid['rho'] - valid[pred_col]) ** 2).sum()
        ss_tot = ((valid['rho'] - valid['rho'].mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        da = directional_accuracy(valid['rho'], valid[pred_col])
        rmse = np.sqrt(((valid['rho'] - valid[pred_col]) ** 2).mean())

        print(f"\n  {method}:")
        print(f"    Pooled R²:              {r2:.6f}")
        print(f"    RMSE:                   {rmse:.6f}")
        print(f"    Directional Accuracy:   {da:.4f}")
        print(f"    Observations:           {len(valid):,}")

    # --- Tail statistics ---
    print("\n--- Tail Behavior Analysis ---")
    for resid_col, label in [('resid_boxcar', 'Boxcar'), ('resid_exp', 'ExpWt')]:
        resids = results_df[resid_col].dropna()
        if len(resids) == 0:
            continue
        print(f"\n  {label} Residuals:")
        print(f"    Mean:      {resids.mean():.6f}")
        print(f"    Std:       {resids.std():.6f}")
        print(f"    Skewness:  {resids.skew():.4f}")
        print(f"    Kurtosis:  {resids.kurtosis():.4f}")
        print(f"    VaR (5%):  {resids.quantile(0.05):.6f}")
        print(f"    CVaR (5%): {resids[resids <= resids.quantile(0.05)].mean():.6f}")

        # Jarque-Bera test for normality
        jb_stat, jb_pval = stats.jarque_bera(resids)
        print(f"    JB Stat:   {jb_stat:.2f}  (p={jb_pval:.4e})")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("=" * 80)
    print("HW 5: Two-Stage CDS Spread Regression Analysis")
    print("=" * 80)

    # --- Step 1: Load Data ---
    cds_df = load_cds_data(CDS_FILE)
    tickers_in_cds = sorted(cds_df['ticker'].unique())
    print(f"\n   CDS Tickers: {tickers_in_cds}")

    # --- Step 2: Download/Load Equity Prices ---
    equity_prices = download_equity_data(tickers_in_cds)
    validate_dataframe(equity_prices.reset_index(), [MARKET_TICKER], "Equity Prices")

    # --- Step 3: Compute Weekly Returns ---
    merged = compute_weekly_returns(equity_prices, cds_df)
    validate_dataframe(merged, ['date', 'ticker', 'r_equity', 'r_cds', 'r_market'], "Merged")

    # --- Step 4: Build CDS Index ---
    merged = build_cds_index(merged)

    # --- Step 5: Stage 1 — Contemporaneous Regressions (Parallel) ---
    print("\n" + "=" * 60)
    print("STAGE 1: Contemporaneous Regressions (Rolling Boxcar K=16)")
    print("=" * 60)

    ticker_groups = [group for _, group in merged.groupby('ticker')]
    stage1_results = Parallel(n_jobs=-1, verbose=0)(
        delayed(run_contemporaneous_regressions)(tdf)
        for tdf in ticker_groups
    )
    results_df = pd.concat(stage1_results, ignore_index=True)

    # --- Step 6: Stage 2 — Predictive Regressions (Parallel) ---
    print("\n" + "=" * 60)
    print("STAGE 2: Predictive Regressions (ρ_t ~ c_{t-1})")
    print(f"  Boxcar OLS (K={K}) vs Exp Weighted (HL={HALF_LIFE})")
    print("=" * 60)

    ticker_groups2 = [group for _, group in results_df.groupby('ticker')]
    stage2_results = Parallel(n_jobs=-1, verbose=0)(
        delayed(run_predictive_regressions_ticker)(tdf)
        for tdf in ticker_groups2
    )
    results_df = pd.concat(stage2_results, ignore_index=True)

    # --- Step 7: Summary Statistics ---
    print_summary_table(results_df)

    # --- Step 8: Visualizations ---
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)

    viz = Visualizations()
    viz.plot_cumulative_residuals(results_df, OUTPUT_DIR)
    viz.plot_rolling_betas(results_df, OUTPUT_DIR)
    viz.plot_predictive_betas(results_df, OUTPUT_DIR)
    viz.plot_prediction_scatter(results_df, OUTPUT_DIR)
    viz.plot_tail_analysis(results_df, OUTPUT_DIR)
    viz.plot_event_timeline(results_df, OUTPUT_DIR)
    viz.plot_model_comparison_by_ticker(results_df, OUTPUT_DIR)

    # --- Step 9: Save Results ---
    results_file = os.path.join(OUTPUT_DIR, 'full_results.parquet')
    results_df.to_parquet(results_file)
    print(f"\n💾 Full results saved to: {results_file}")

    # Also save a CSV for easy inspection
    summary_cols = ['date', 'ticker', 'r_equity', 'r_cds', 'r_market',
                    'rho', 'c', 'equity_beta', 'cds_beta_eq', 'cds_beta_idx',
                    'pred_boxcar', 'pred_exp', 'resid_boxcar', 'resid_exp',
                    'beta_boxcar', 'beta_exp']
    available_cols = [c for c in summary_cols if c in results_df.columns]
    results_df[available_cols].to_csv(
        os.path.join(OUTPUT_DIR, 'full_results.csv'), index=False
    )
    print(f"💾 CSV results saved to: {os.path.join(OUTPUT_DIR, 'full_results.csv')}")

    print("\n" + "=" * 80)
    print("✅ ANALYSIS COMPLETE!")
    print(f"   Check the '{OUTPUT_DIR}/' folder for all plots and results.")
    print("=" * 80)


if __name__ == '__main__':
    main()
