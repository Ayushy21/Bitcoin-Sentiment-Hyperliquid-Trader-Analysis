# Bitcoin Sentiment & Hyperliquid Trader Performance Analysis

Exploring the relationship between Bitcoin Fear/Greed market sentiment and trader performance on Hyperliquid DEX.

## How to Run

### Step 1: Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scipy
```

### Step 2: Run the Analysis

```bash
python analysis.py
```

This will:
- Load both CSV datasets
- Merge trades with sentiment data
- Generate 10 visualizations in the `output/` folder
- Run statistical tests (Pearson, Spearman, ANOVA)
- Print key insights and strategy recommendations
- Save a full report to `output/analysis_report.txt`

### Step 3: View the Dashboard

```bash
python -m http.server 8080
```

Then open **http://localhost:8080/dashboard.html** in your browser.

## Project Structure

```
├── analysis.py              # Main analysis script
├── dashboard.html           # Interactive HTML dashboard
├── fear_greed_index.csv     # Bitcoin Fear/Greed Index (2018-2025)
├── historical_data.csv      # Hyperliquid trader data
└── output/
    ├── 01_fear_greed_timeline.png
    ├── 02_volume_by_sentiment.png
    ├── 03_pnl_by_sentiment.png
    ├── 04_buy_sell_by_sentiment.png
    ├── 05_correlation_heatmap.png
    ├── 06_sentiment_vs_pnl.png
    ├── 07_activity_vs_sentiment.png
    ├── 08_coin_sentiment_pnl.png
    ├── 09_trader_ranking.png
    ├── 10_crossed_by_sentiment.png
    └── analysis_report.txt
```

## Key Findings

| Metric | Result |
|--------|--------|
| Total Trades Analyzed | 211,218 |
| Unique Traders | 32 |
| Coins Traded | 246 |
| Best Sentiment for PnL | Extreme Greed ($5,570.69 avg) |
| Highest Win Rate | Extreme Greed (68.5%) |
| Most Active Period | Extreme Fear (135.2 trades/day) |

## Tech Stack

- **Python 3** — pandas, numpy, matplotlib, seaborn, scipy
- **HTML/CSS** — Interactive dashboard
