"""
BENCHMARKS ONLY — Buy & Hold + 60/40
=====================================
Calcule UNIQUEMENT les deux benchmarks passifs demandés par le relecteur, sur
exactement la même période de test que l'étude principale (même univers, même
split 70/30, même fenêtre). Aucun agent RL n'est réentraîné : le script tourne
en quelques secondes.

Nécessite une connexion internet (Yahoo Finance).

USAGE
-----
    python benchmarks_only.py
    python benchmarks_only.py --bond-ticker BND      # autre ETF obligataire

SORTIE
------
    benchmarks_output/table1_benchmarks.md / .csv
    Colonnes à ajouter au Tableau 1 de l'article.
"""
import argparse
import os
import numpy as np
import pandas as pd

# --- Doit être IDENTIQUE à l'étude principale ---
SPY_TOP50 = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "BRK-B", "UNH", "JNJ",
    "XOM", "JPM", "V", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "LLY",
    "PEP", "KO", "AVGO", "COST", "TMO", "MCD", "WMT", "CSCO", "ACN", "ABT",
    "DHR", "ADBE", "CRM", "VZ", "TXN", "NEE", "NKE", "CMCSA", "PM", "RTX",
    "WFC", "BMY", "UPS", "ORCL", "AMD", "QCOM", "HON", "INTC", "T", "CAT",
]
START, END = "2015-01-01", "2025-12-31"
WINDOW, TRAIN_RATIO = 50, 0.7


def download_price_data(tickers, start, end):
    import yfinance as yf
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
    if not isinstance(data.columns, pd.MultiIndex):
        prices.columns = tickers
    valid = prices.columns[prices.isna().mean() < 0.05]
    prices = prices[valid].dropna(axis=0, how="any")
    print(f"  {prices.shape[1]} tickers valides, {prices.shape[0]} observations.")
    return prices


def compute_performance(returns, periods_per_year=252, risk_free_rate=0.0):
    """Identique à l'étude principale (mêmes formules, mêmes arrondis)."""
    returns = returns.dropna()
    cum_curve = (1 + returns).cumprod()
    cumulative_return = cum_curve.iloc[-1] - 1.0
    n_years = len(returns) / periods_per_year
    annual_return = (1 + cumulative_return) ** (1 / max(n_years, 1e-6)) - 1.0
    excess = returns - risk_free_rate / periods_per_year
    sharpe = (excess.mean() / (excess.std() + 1e-9)) * np.sqrt(periods_per_year)
    downside = excess[excess < 0]
    downside_std = downside.std() if len(downside) > 0 else 1e-9
    sortino = (excess.mean() / (downside_std + 1e-9)) * np.sqrt(periods_per_year)
    drawdown = cum_curve / cum_curve.cummax() - 1.0
    var_95 = np.percentile(returns, 5)
    cvar_95 = returns[returns <= var_95].mean()
    return {
        "Annual return (%)": round(annual_return * 100, 2),
        "Cumulative return (%)": round(cumulative_return * 100, 2),
        "Sharpe ratio": round(sharpe, 3),
        "Sortino ratio": round(sortino, 3),
        "Maximum Drawdown (%)": round(drawdown.min() * 100, 2),
        "VaR 95% (%)": round(var_95 * 100, 2),
        "CVaR 95% (%)": round(cvar_95 * 100, 2),
    }


def buy_and_hold_backtest(prices, start_idx):
    """Équipondéré au premier jour du test, JAMAIS rééquilibré (indice passif)."""
    p = prices.iloc[start_idx:]
    port_value = (p / p.iloc[0]).mean(axis=1)
    return port_value.pct_change().dropna()


def sixty_forty_backtest(prices, start_idx, start, end, bond_ticker="AGG"):
    """60% actions équipondérées + 40% obligations, mix constant."""
    try:
        bond_px = download_price_data([bond_ticker], start, end)
    except Exception as e:
        print(f"  [60/40] ETF obligataire indisponible ({e}) — ignoré.")
        return None
    stock_ret = prices.pct_change().mean(axis=1)
    bond_ret = bond_px.iloc[:, 0].pct_change()
    port = (0.60 * stock_ret + 0.40 * bond_ret).dropna()
    return port[port.index >= prices.index[start_idx]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bond-ticker", default="AGG")
    ap.add_argument("--out", default="benchmarks_output")
    # parse_known_args : ignore les arguments injectés par Jupyter/Colab (ex. -f kernel.json)
    args, _ = ap.parse_known_args()
    os.makedirs(args.out, exist_ok=True)

    print("[1/3] Téléchargement des prix...")
    prices = download_price_data(SPY_TOP50, START, END)

    n = len(prices)
    train_end_idx = int(n * TRAIN_RATIO)
    test_start = prices.index[train_end_idx]
    print(f"[2/3] Période de test : {test_start.date()} -> {prices.index[-1].date()}")

    print("[3/3] Calcul des benchmarks...")
    results = {"Buy & Hold": compute_performance(buy_and_hold_backtest(prices, train_end_idx))}
    sf = sixty_forty_backtest(prices, train_end_idx, START, END, args.bond_ticker)
    if sf is not None:
        results["60/40"] = compute_performance(sf)

    table = pd.DataFrame(results)
    table.to_csv(f"{args.out}/table1_benchmarks.csv")
    with open(f"{args.out}/table1_benchmarks.md", "w", encoding="utf-8") as f:
        f.write("## Benchmarks (test period)\n\n" + table.to_markdown() + "\n")

    print("\n" + table.to_markdown())
    print(f"\nExporté dans {args.out}/ — envoyez-moi ce dossier.")


if __name__ == "__main__":
    main()
