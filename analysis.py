"""
Bitcoin Market Sentiment & Hyperliquid Trader Performance Analysis
================================================================
Explores the relationship between Fear/Greed index and trader behavior/performance.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore')

OUT = r'c:\Users\asus\OneDrive\Desktop\newproj\output'
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'figure.figsize': (14, 8), 'font.size': 12,
    'axes.titlesize': 14, 'axes.labelsize': 12,
    'figure.dpi': 150, 'savefig.bbox': 'tight'
})

# ── 1. LOAD & CLEAN ──────────────────────────────────────────────
print("=" * 60)
print("LOADING DATA...")
fg = pd.read_csv(r'c:\Users\asus\OneDrive\Desktop\newproj\fear_greed_index.csv')
hd = pd.read_csv(r'c:\Users\asus\OneDrive\Desktop\newproj\historical_data.csv')

fg['date'] = pd.to_datetime(fg['date'])
fg = fg.sort_values('date').reset_index(drop=True)

# Parse historical data timestamps
hd['Timestamp IST'] = hd['Timestamp IST'].astype(str)
hd['trade_date'] = pd.to_datetime(hd['Timestamp IST'], format='%d-%m-%Y %H:%M', errors='coerce')
hd = hd.dropna(subset=['trade_date'])
hd['date'] = hd['trade_date'].dt.date
hd['date'] = pd.to_datetime(hd['date'])

# Clean numeric columns
for col in ['Execution Price', 'Size Tokens', 'Size USD', 'Closed PnL', 'Fee']:
    hd[col] = pd.to_numeric(hd[col], errors='coerce')

print(f"Fear/Greed Index: {len(fg)} rows, {fg['date'].min()} to {fg['date'].max()}")
print(f"Historical Trades: {len(hd)} rows, {hd['date'].min()} to {hd['date'].max()}")
print(f"Unique Traders: {hd['Account'].nunique()}")
print(f"Unique Coins: {hd['Coin'].nunique()}")
print(f"Coins traded: {hd['Coin'].unique()[:20]}")

# ── 2. MERGE DATASETS ────────────────────────────────────────────
merged = hd.merge(fg[['date','value','classification']], on='date', how='left')
merged = merged.dropna(subset=['value'])
print(f"\nMerged dataset: {len(merged)} rows with sentiment data")

# ── 3. FEATURE ENGINEERING ────────────────────────────────────────
# Daily aggregations per trader
daily = merged.groupby(['Account', 'date', 'classification', 'value']).agg(
    total_trades=('Closed PnL', 'count'),
    total_pnl=('Closed PnL', 'sum'),
    total_volume=('Size USD', 'sum'),
    avg_trade_size=('Size USD', 'mean'),
    num_buys=('Side', lambda x: (x == 'BUY').sum()),
    num_sells=('Side', lambda x: (x == 'SELL').sum()),
    avg_price=('Execution Price', 'mean'),
    total_fees=('Fee', 'sum'),
    num_coins=('Coin', 'nunique')
).reset_index()

daily['win_rate'] = (daily['total_pnl'] > 0).astype(int)
daily['net_pnl'] = daily['total_pnl'] - daily['total_fees']
daily['buy_sell_ratio'] = daily['num_buys'] / daily['num_sells'].replace(0, np.nan)

# Sentiment buckets
def sentiment_bucket(v):
    if v <= 25: return 'Extreme Fear'
    elif v <= 45: return 'Fear'
    elif v <= 55: return 'Neutral'
    elif v <= 75: return 'Greed'
    else: return 'Extreme Greed'

daily['sentiment_bucket'] = daily['value'].apply(sentiment_bucket)

print("\n" + "=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"\nSentiment Distribution in Trading Days:")
print(daily['sentiment_bucket'].value_counts().to_string())

# ── 4. ANALYSIS & VISUALIZATIONS ─────────────────────────────────

# --- Fig 1: Fear/Greed Index Over Time ---
fig, ax = plt.subplots(figsize=(16, 6))
colors_map = {'Extreme Fear': '#ff4444', 'Fear': '#ff8800',
              'Neutral': '#888888', 'Greed': '#44bb44', 'Extreme Greed': '#0088ff'}
for cls in fg['classification'].unique():
    mask = fg['classification'] == cls
    ax.scatter(fg.loc[mask, 'date'], fg.loc[mask, 'value'],
               c=colors_map.get(cls, '#888'), label=cls, s=5, alpha=0.6)
ax.set_title('Bitcoin Fear & Greed Index Over Time')
ax.set_xlabel('Date'); ax.set_ylabel('Index Value')
ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
ax.legend(markerscale=4)
plt.savefig(f'{OUT}/01_fear_greed_timeline.png')
plt.close()
print("\n[OK] Saved: 01_fear_greed_timeline.png")

# --- Fig 2: Trading Volume by Sentiment ---
vol_by_sent = daily.groupby('sentiment_bucket')['total_volume'].agg(['mean','median','sum','count'])
order = ['Extreme Fear','Fear','Neutral','Greed','Extreme Greed']
vol_by_sent = vol_by_sent.reindex(order)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
palette = [colors_map[s] for s in order if s in vol_by_sent.index]
vol_by_sent['mean'].plot(kind='bar', ax=axes[0], color=palette)
axes[0].set_title('Average Daily Trading Volume by Sentiment')
axes[0].set_ylabel('Volume (USD)'); axes[0].tick_params(axis='x', rotation=45)

vol_by_sent['count'].plot(kind='bar', ax=axes[1], color=palette)
axes[1].set_title('Number of Trading Days by Sentiment')
axes[1].set_ylabel('Count'); axes[1].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(f'{OUT}/02_volume_by_sentiment.png')
plt.close()
print("[OK] Saved: 02_volume_by_sentiment.png")

# --- Fig 3: PnL Distribution by Sentiment ---
fig, ax = plt.subplots(figsize=(14, 7))
pnl_data = []
for s in order:
    d = daily[daily['sentiment_bucket'] == s]['total_pnl']
    if len(d) > 0:
        pnl_data.append(d.values)
    else:
        pnl_data.append([0])

bp = ax.boxplot(pnl_data, labels=[s for s in order], patch_artist=True, showfliers=False)
for patch, color in zip(bp['boxes'], palette):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax.set_title('PnL Distribution by Market Sentiment')
ax.set_ylabel('Closed PnL (USD)'); ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
plt.savefig(f'{OUT}/03_pnl_by_sentiment.png')
plt.close()
print("[OK] Saved: 03_pnl_by_sentiment.png")

# --- Fig 4: Trade Side Preference by Sentiment ---
side_pref = daily.groupby('sentiment_bucket')[['num_buys','num_sells']].mean().reindex(order)
fig, ax = plt.subplots(figsize=(12, 7))
x = np.arange(len(side_pref))
w = 0.35
ax.bar(x - w/2, side_pref['num_buys'], w, label='BUY', color='#44bb44', alpha=0.8)
ax.bar(x + w/2, side_pref['num_sells'], w, label='SELL', color='#ff4444', alpha=0.8)
ax.set_xticks(x); ax.set_xticklabels(side_pref.index, rotation=30)
ax.set_title('Average Buy vs Sell Trades by Sentiment')
ax.set_ylabel('Average Number of Trades'); ax.legend()
plt.savefig(f'{OUT}/04_buy_sell_by_sentiment.png')
plt.close()
print("[OK] Saved: 04_buy_sell_by_sentiment.png")

# --- Fig 5: Correlation Heatmap ---
corr_cols = ['value', 'total_trades', 'total_pnl', 'total_volume', 'avg_trade_size',
             'num_buys', 'num_sells', 'total_fees']
corr_data = daily[corr_cols].dropna()
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr_data.corr(), annot=True, cmap='RdYlGn', center=0,
            fmt='.2f', ax=ax, square=True)
ax.set_title('Correlation Matrix: Sentiment vs Trading Metrics')
plt.savefig(f'{OUT}/05_correlation_heatmap.png')
plt.close()
print("[OK] Saved: 05_correlation_heatmap.png")

# --- Fig 6: Scatter - Sentiment Value vs PnL ---
fig, ax = plt.subplots(figsize=(14, 7))
scatter = ax.scatter(daily['value'], daily['total_pnl'],
                     c=daily['value'], cmap='RdYlGn', alpha=0.5, s=20)
plt.colorbar(scatter, label='Fear/Greed Index')
z = np.polyfit(daily['value'].dropna(), daily.loc[daily['value'].notna(), 'total_pnl'], 1)
p = np.poly1d(z)
xline = np.linspace(daily['value'].min(), daily['value'].max(), 100)
ax.plot(xline, p(xline), "r--", alpha=0.8, linewidth=2, label=f'Trend (slope={z[0]:.2f})')
ax.set_title('Sentiment Index vs Trading PnL')
ax.set_xlabel('Fear/Greed Index Value'); ax.set_ylabel('Total PnL (USD)')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5); ax.legend()
plt.savefig(f'{OUT}/06_sentiment_vs_pnl.png')
plt.close()
print("[OK] Saved: 06_sentiment_vs_pnl.png")

# --- Fig 7: Trade Frequency Over Time with Sentiment ---
daily_counts = merged.groupby('date').agg(
    trades=('Closed PnL', 'count'), sentiment=('value', 'first')).reset_index()

fig, ax1 = plt.subplots(figsize=(16, 7))
ax1.bar(daily_counts['date'], daily_counts['trades'], alpha=0.6, color='steelblue', label='Trades')
ax1.set_ylabel('Number of Trades', color='steelblue')
ax2 = ax1.twinx()
ax2.plot(daily_counts['date'], daily_counts['sentiment'], color='orange', alpha=0.8, linewidth=1.5, label='Sentiment')
ax2.set_ylabel('Fear/Greed Index', color='orange')
ax1.set_title('Trading Activity vs Market Sentiment Over Time')
fig.legend(loc='upper left', bbox_to_anchor=(0.12, 0.95))
plt.savefig(f'{OUT}/07_activity_vs_sentiment.png')
plt.close()
print("[OK] Saved: 07_activity_vs_sentiment.png")

# --- Fig 8: Per-Coin Performance by Sentiment ---
merged['sentiment_bucket'] = merged['value'].apply(sentiment_bucket)
coin_sent = merged.groupby(['Coin', 'sentiment_bucket']).agg(
    total_pnl=('Closed PnL', 'sum'),
    trade_count=('Closed PnL', 'count'),
    avg_size=('Size USD', 'mean')
).reset_index()

top_coins = merged.groupby('Coin')['Size USD'].sum().nlargest(8).index.tolist()
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for i, coin in enumerate(top_coins):
    ax = axes[i//4][i%4]
    cd = coin_sent[coin_sent['Coin'] == coin].set_index('sentiment_bucket')
    cd = cd.reindex(order)
    colors = [colors_map.get(s, '#888') for s in cd.index]
    cd['total_pnl'].plot(kind='bar', ax=ax, color=colors)
    ax.set_title(f'{coin}'); ax.tick_params(axis='x', rotation=45, labelsize=8)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
plt.suptitle('Total PnL by Sentiment for Top 8 Coins', fontsize=16)
plt.tight_layout()
plt.savefig(f'{OUT}/08_coin_sentiment_pnl.png')
plt.close()
print("[OK] Saved: 08_coin_sentiment_pnl.png")

# --- Fig 9: Trader Performance Ranking ---
trader_perf = daily.groupby('Account').agg(
    total_pnl=('total_pnl', 'sum'),
    total_volume=('total_volume', 'sum'),
    trade_days=('date', 'nunique'),
    avg_daily_pnl=('total_pnl', 'mean'),
    total_fees=('total_fees', 'sum')
).reset_index().sort_values('total_pnl', ascending=False)

trader_perf['account_short'] = trader_perf['Account'].str[:10] + '...'

fig, ax = plt.subplots(figsize=(14, 8))
colors = ['#44bb44' if x > 0 else '#ff4444' for x in trader_perf['total_pnl']]
ax.barh(trader_perf['account_short'], trader_perf['total_pnl'], color=colors)
ax.set_title('Trader Performance Ranking (Total PnL)')
ax.set_xlabel('Total PnL (USD)')
ax.axvline(x=0, color='gray', linestyle='--')
plt.savefig(f'{OUT}/09_trader_ranking.png')
plt.close()
print("[OK] Saved: 09_trader_ranking.png")

# --- Fig 10: Leverage & Risk Analysis ---
if 'Crossed' in merged.columns:
    crossed_sent = merged.groupby(['sentiment_bucket', 'Crossed']).size().unstack(fill_value=0)
    crossed_sent = crossed_sent.reindex(order)
    fig, ax = plt.subplots(figsize=(12, 7))
    crossed_sent.plot(kind='bar', stacked=True, ax=ax, colormap='RdYlGn')
    ax.set_title('Crossed (Limit vs Market) Orders by Sentiment')
    ax.set_ylabel('Number of Trades')
    ax.tick_params(axis='x', rotation=45)
    plt.savefig(f'{OUT}/10_crossed_by_sentiment.png')
    plt.close()
    print("[OK] Saved: 10_crossed_by_sentiment.png")

# ── 5. STATISTICAL TESTS ─────────────────────────────────────────
print("\n" + "=" * 60)
print("STATISTICAL ANALYSIS")
print("=" * 60)

# Pearson correlation
r, p = stats.pearsonr(daily['value'].dropna(), daily.loc[daily['value'].notna(), 'total_pnl'])
print(f"\nPearson Correlation (Sentiment vs PnL): r={r:.4f}, p={p:.4f}")
print(f"  → {'Statistically significant' if p < 0.05 else 'NOT statistically significant'}")

# Spearman correlation
rs, ps = stats.spearmanr(daily['value'].dropna(), daily.loc[daily['value'].notna(), 'total_pnl'])
print(f"Spearman Correlation (Sentiment vs PnL): rs={rs:.4f}, p={ps:.4f}")

# ANOVA: PnL across sentiment groups
groups = [daily[daily['sentiment_bucket']==s]['total_pnl'].dropna() for s in order if len(daily[daily['sentiment_bucket']==s]) > 0]
if len(groups) >= 2:
    f_stat, p_anova = stats.f_oneway(*groups)
    print(f"\nANOVA (PnL across sentiment groups): F={f_stat:.4f}, p={p_anova:.4f}")
    print(f"  → {'Significant difference' if p_anova < 0.05 else 'No significant difference'} across groups")

# Volume comparison
r_vol, p_vol = stats.pearsonr(daily['value'].dropna(), daily.loc[daily['value'].notna(), 'total_volume'])
print(f"\nCorrelation (Sentiment vs Volume): r={r_vol:.4f}, p={p_vol:.4f}")

# ── 6. KEY METRICS SUMMARY ───────────────────────────────────────
print("\n" + "=" * 60)
print("KEY METRICS BY SENTIMENT")
print("=" * 60)

summary = daily.groupby('sentiment_bucket').agg(
    avg_pnl=('total_pnl', 'mean'),
    median_pnl=('total_pnl', 'median'),
    total_pnl=('total_pnl', 'sum'),
    avg_volume=('total_volume', 'mean'),
    avg_trades=('total_trades', 'mean'),
    trading_days=('date', 'nunique'),
    win_rate=('win_rate', 'mean')
).reindex(order)

summary['win_rate'] = summary['win_rate'] * 100
print(summary.to_string())

# ── 7. ACTIONABLE INSIGHTS ───────────────────────────────────────
print("\n" + "=" * 60)
print("KEY INSIGHTS & TRADING STRATEGY RECOMMENDATIONS")
print("=" * 60)

best = summary['avg_pnl'].idxmax()
worst = summary['avg_pnl'].idxmin()
highest_wr = summary['win_rate'].idxmax()
most_active = summary['avg_trades'].idxmax()

insights = f"""
1. BEST PERFORMING SENTIMENT: {best}
   Average PnL: ${summary.loc[best,'avg_pnl']:.2f}
   Win Rate: {summary.loc[best,'win_rate']:.1f}%

2. WORST PERFORMING SENTIMENT: {worst}
   Average PnL: ${summary.loc[worst,'avg_pnl']:.2f}
   Win Rate: {summary.loc[worst,'win_rate']:.1f}%

3. HIGHEST WIN RATE: {highest_wr} ({summary.loc[highest_wr,'win_rate']:.1f}%)

4. MOST ACTIVE SENTIMENT: {most_active}
   Avg Trades/Day: {summary.loc[most_active,'avg_trades']:.1f}

5. CORRELATION INSIGHT:
   Sentiment-PnL correlation: {r:.4f} ({'positive' if r > 0 else 'negative'})
   This suggests {'higher sentiment values (greed) correlate with better returns' if r > 0 else 'lower sentiment values (fear) correlate with better returns'}

6. STRATEGY RECOMMENDATIONS:
   • During '{best}' periods: INCREASE position sizes (historically best returns)
   • During '{worst}' periods: REDUCE exposure or tighten stops
   • Monitor sentiment transitions for entry/exit signals
   • Use sentiment as a CONFIRMING indicator, not sole signal
"""
print(insights)

# ── 8. SAVE REPORT ────────────────────────────────────────────────
with open(f'{OUT}/analysis_report.txt', 'w') as f:
    f.write("BITCOIN MARKET SENTIMENT & TRADER PERFORMANCE ANALYSIS\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Data Period: {fg['date'].min()} to {fg['date'].max()}\n")
    f.write(f"Total Trades Analyzed: {len(merged)}\n")
    f.write(f"Unique Traders: {hd['Account'].nunique()}\n")
    f.write(f"Unique Coins: {hd['Coin'].nunique()}\n\n")
    f.write("KEY METRICS BY SENTIMENT\n")
    f.write("-" * 40 + "\n")
    f.write(summary.to_string())
    f.write(f"\n\nSTATISTICAL TESTS\n")
    f.write("-" * 40 + "\n")
    f.write(f"Pearson r={r:.4f}, p={p:.4f}\n")
    f.write(f"Spearman rs={rs:.4f}, p={ps:.4f}\n")
    if len(groups) >= 2:
        f.write(f"ANOVA F={f_stat:.4f}, p={p_anova:.4f}\n")
    f.write(insights)

print(f"\n[OK] Full report saved to: {OUT}/analysis_report.txt")
print(f"[OK] All visualizations saved to: {OUT}/")
print("\nAnalysis complete!")
