"""
================================================================================
RL-Kelly Portfolio Optimization — SCRIPT COMPLET A EXECUTER EN LOCAL
================================================================================
Article : "Does the Kelly Criterion Improve Reinforcement Learning Portfolio
Management? Evidence from the S&P 500 Market"
Auteur : Hicham Faraji

SCRIPT UNIQUE ET AUTONOME (v1.1.0 — poche de liquidité + benchmarks passifs) : ne nécessite aucun
autre fichier. Il contient l'étude complète (figures + tableaux) ET la
vérification de robustesse multi-graines, pilotées par l'option --mode.
Cette version ajoute une 5e stratégie, RL-Kelly-Cash, dans laquelle le critère
de Kelly contrôle réellement l'exposition globale (w_i = softmax_i x f_i, le
reliquat 1 - somme étant placé en liquidité) au lieu d'être renormalisé à 100 %.

CE SCRIPT NECESSITE UNE CONNEXION INTERNET (téléchargement des données S&P 500
via Yahoo Finance). Il doit être exécuté sur votre machine personnelle, pas
dans un environnement sandboxé sans accès réseau.

CE QUE FAIT CE SCRIPT :
  1. Télécharge les prix réels des actions S&P 500 (Yahoo Finance)
  2. Calcule les indicateurs techniques (SMA, RSI, MACD, momentum, volatilité)
  3. Backteste 5 stratégies : Markowitz, Equal Weight, RL (PPO),
       RL-Kelly (PPO+Kelly renormalisé) et RL-Kelly-Cash (Kelly + poche de liquidité),
       plus 2 benchmarks passifs : Buy & Hold (équipondéré, jamais rééquilibré) et 60/40
  4. Calcule tous les indicateurs de performance (Sharpe, Sortino, MDD, VaR, CVaR)
  5. Exécute les tests statistiques (t de Student apparié, Wilcoxon)
  6. GENERE TOUTES LES FIGURES en PNG haute résolution (300 dpi) :
       - fig1_cumulative_returns.png   : courbes d'évolution du capital
       - fig2_drawdown.png             : drawdown comparé des stratégies
       - fig3_rolling_sharpe.png       : Sharpe ratio glissant (126 jours)
       - fig4_weights_heatmap_rlkelly.png : évolution des poids du portefeuille RL-Kelly
       - fig5_kelly_fraction.png       : évolution de la fraction de Kelly moyenne
       - fig6_performance_bars.png     : comparaison en barres des indicateurs clés
       - fig7_crisis_zoom.png          : zoom sur une période de crise (ex. COVID)
  7. EXPORTE TOUS LES TABLEAUX en CSV ET en Markdown, prêts à coller dans l'article :
       - table1_performance_comparison.csv / .md
       - table2_statistical_tests.csv / .md
       - table3_yearly_returns.csv / .md
  8. Sauvegarde un résumé JSON complet (results_summary.json) pour audit/traçabilité
  9. (mode robustness/both) Réentraîne RL, RL-Kelly et RL-Kelly-Cash sur
       plusieurs graines aléatoires et exporte le "Tableau 4" (moyenne ± écart-type) :
       - tables/table4_robustness_multiseed.csv / .md
       - robustness_multiseed.json

INSTALLATION :
    pip install gymnasium stable-baselines3 yfinance pandas numpy scipy matplotlib seaborn --break-system-packages

USAGE :
    # Étude + robustesse (par défaut) :
    python rl_kelly_study.py

    # Étude seule (figures + tableaux 1 à 3) :
    python rl_kelly_study.py --mode study

    # Robustesse seule (5 graines) :
    python rl_kelly_study.py --mode robustness --seeds 42 123 2024 7 99

    # Test rapide (entraînement plus court) :
    python rl_kelly_study.py --timesteps 50000

    Options de --tickers :
      "SPY_TOP50"      -> liste pré-définie de 50 grandes capitalisations (par défaut)
      "AAPL MSFT ..."  -> liste personnalisée de tickers séparés par des espaces

    NOTE : --mode both lance 15 entraînements PPO pour la robustesse (5 graines
    x 3 agents : RL, RL-Kelly, RL-Kelly-Cash), en plus de l'étude (4 entraînements).
    Comptez ~2 à 5 h sur CPU à 200k pas. Pour un essai rapide : --timesteps 50000.

APRES EXECUTION :
    Un dossier "study_output/" est créé contenant toutes les figures et tous
    les tableaux (1 à 4). Renvoyez ce dossier (ou son contenu) afin de finaliser
    l'intégration dans le document Word de l'article.
================================================================================
"""

import argparse
import json
import os
import warnings
from dataclasses import dataclass
from typing import List, Dict, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUTPUT_DIR = "study_output"


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "figures"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "tables"), exist_ok=True)


# Liste par défaut : 50 grandes capitalisations représentatives du S&P 500,
# couvrant plusieurs secteurs (tech, finance, santé, énergie, consommation).
SPY_TOP50 = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "BRK-B", "JPM", "JNJ", "V",
    "PG", "UNH", "HD", "MA", "XOM", "CVX", "ABBV", "PFE", "KO", "PEP",
    "COST", "MRK", "WMT", "BAC", "DIS", "ADBE", "CSCO", "CRM", "ACN", "MCD",
    "ABT", "TMO", "LIN", "DHR", "NKE", "TXN", "NEE", "PM", "UPS", "RTX",
    "HON", "LOW", "INTC", "QCOM", "IBM", "GE", "CAT", "AMD", "SBUX", "GS",
]


# ============================================================
# 1. TELECHARGEMENT ET PREPARATION DES DONNEES
# ============================================================

def download_price_data(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    import yfinance as yf
    print(f"  Téléchargement de {len(tickers)} tickers depuis Yahoo Finance ({start} -> {end})...")
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=True, threads=True)
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]]
        prices.columns = tickers
    # Garder seulement les colonnes avec suffisamment de données, puis dropna strict
    valid_cols = prices.columns[prices.isna().mean() < 0.05]
    prices = prices[valid_cols].dropna(axis=0, how="any")
    print(f"  {prices.shape[1]} tickers valides retenus, {prices.shape[0]} observations journalières.")
    return prices


def compute_technical_indicators(prices: pd.DataFrame, window_short: int = 10,
                                  window_long: int = 50, rsi_period: int = 14) -> Dict[str, pd.DataFrame]:
    returns = prices.pct_change().fillna(0.0)
    sma_short = prices.rolling(window_short).mean()
    sma_long = prices.rolling(window_long).mean()
    momentum = prices / prices.shift(window_short) - 1.0
    volatility = returns.rolling(window_short).std().fillna(0.0)

    delta = prices.diff()
    gain = delta.clip(lower=0).rolling(rsi_period).mean()
    loss = (-delta.clip(upper=0)).rolling(rsi_period).mean()
    rs = gain / (loss + 1e-9)
    rsi = (100 - (100 / (1 + rs))).fillna(50.0) / 100.0

    ema12 = prices.ewm(span=12, adjust=False).mean()
    ema26 = prices.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal
    macd_norm = (macd_hist / (prices + 1e-9)).fillna(0.0)

    return {
        "returns": returns,
        "sma_short": (sma_short / prices - 1.0).fillna(0.0),
        "sma_long": (sma_long / prices - 1.0).fillna(0.0),
        "momentum": momentum.fillna(0.0),
        "volatility": volatility,
        "rsi": rsi,
        "macd": macd_norm,
    }


# ============================================================
# 2. CRITERE DE KELLY
# ============================================================

@dataclass
class KellyConfig:
    lookback: int = 60
    fractional: float = 0.5
    min_fraction: float = 0.0
    max_fraction: float = 1.0


def kelly_fraction(returns_window: np.ndarray, cfg: KellyConfig) -> float:
    if len(returns_window) < 5:
        return 0.0
    gains = returns_window[returns_window > 0]
    losses = returns_window[returns_window < 0]
    p = len(gains) / len(returns_window)
    q = 1.0 - p
    avg_gain = gains.mean() if len(gains) > 0 else 0.0
    avg_loss = abs(losses.mean()) if len(losses) > 0 else 1e-6
    b = avg_gain / (avg_loss + 1e-9)
    if b <= 0:
        return 0.0
    f_star = (b * p - q) / b
    f_star *= cfg.fractional
    return float(np.clip(f_star, cfg.min_fraction, cfg.max_fraction))


def kelly_weights(returns_matrix: pd.DataFrame, t: int, cfg: KellyConfig) -> np.ndarray:
    start = max(0, t - cfg.lookback)
    window = returns_matrix.iloc[start:t]
    return np.array([kelly_fraction(window[col].values, cfg) for col in returns_matrix.columns])


# ============================================================
# 3. ENVIRONNEMENT GYMNASIUM
# ============================================================

import gymnasium as gym
from gymnasium import spaces


class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, prices: pd.DataFrame, indicators: Dict[str, pd.DataFrame],
                 window: int = 50, transaction_cost: float = 0.001,
                 risk_lambda: float = 0.1, use_kelly: bool = False,
                 kelly_cfg: Optional[KellyConfig] = None, kelly_mode: str = "renorm",
                 start_idx: int = None, end_idx: int = None):
        super().__init__()
        self.prices = prices.reset_index(drop=True)
        self.returns = indicators["returns"].reset_index(drop=True)
        self.indicators = {k: v.reset_index(drop=True) for k, v in indicators.items()}
        self.n_assets = prices.shape[1]
        self.window = window
        self.transaction_cost = transaction_cost
        self.risk_lambda = risk_lambda
        self.use_kelly = use_kelly
        self.kelly_mode = kelly_mode
        self.kelly_cfg = kelly_cfg or KellyConfig()
        self.start_idx = start_idx if start_idx is not None else window
        self.end_idx = end_idx if end_idx is not None else len(self.returns) - 1

        self.action_space = spaces.Box(low=-5.0, high=5.0, shape=(self.n_assets,), dtype=np.float32)
        n_features_per_asset = 6
        obs_dim = self.n_assets * n_features_per_asset + self.n_assets
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.t = None
        self.weights = None
        self.portfolio_value = None
        self.kelly_fraction_history = []

    def _get_obs(self) -> np.ndarray:
        feats = []
        for key in ["returns", "sma_short", "sma_long", "momentum", "rsi", "macd"]:
            feats.append(self.indicators[key].iloc[self.t].values)
        feats.append(self.weights)
        return np.concatenate(feats).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = self.start_idx
        self.weights = np.ones(self.n_assets) / self.n_assets
        self.portfolio_value = 1.0
        self.kelly_fraction_history = []
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        exp_a = np.exp(action - np.max(action))
        rl_weights = exp_a / np.sum(exp_a)

        if self.use_kelly:
            kf = kelly_weights(self.returns, self.t, self.kelly_cfg)
            self.kelly_fraction_history.append(kf.mean())
            if self.kelly_mode == "cash":
                # Kelly dimensionne réellement l'exposition : w_i = softmax_i * f_i, avec
                # f_i in [0,1]. La somme des poids est <= 1 ; le reliquat (1 - somme) est
                # placé en liquidité, rémunéré au taux sans risque (= 0 ici). C'est ce canal
                # de cash qui restaure le rôle protecteur du critère de Kelly.
                new_weights = rl_weights * kf
            else:
                # Variante "renorm" (par défaut) : repondération ramenée à somme unitaire,
                # donc exposition toujours égale à 100 % du capital (Kelly neutralisé).
                combined = rl_weights * (kf + 1e-6)
                new_weights = combined / combined.sum() if combined.sum() > 0 else rl_weights
        else:
            new_weights = rl_weights

        turnover = np.abs(new_weights - self.weights).sum()
        if self.use_kelly and self.kelly_mode == "cash":
            turnover += abs(self.weights.sum() - new_weights.sum())  # variation de la poche cash
        cost = turnover * self.transaction_cost

        period_returns = self.returns.iloc[self.t].values
        gross_return = float(np.dot(new_weights, period_returns))
        net_return = gross_return - cost

        local_vol = self.indicators["volatility"].iloc[self.t].values
        portfolio_vol = float(np.dot(new_weights, local_vol))
        reward = net_return - self.risk_lambda * portfolio_vol

        self.portfolio_value *= (1.0 + net_return)
        self.weights = new_weights
        self.t += 1

        terminated = self.t >= self.end_idx
        truncated = False
        info = {"portfolio_value": self.portfolio_value, "weights": new_weights.copy(),
                 "gross_return": gross_return, "net_return": net_return}

        obs = self._get_obs() if not terminated else np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, reward, terminated, truncated, info


# ============================================================
# 4. BASELINES
# ============================================================

def equal_weight_backtest(returns: pd.DataFrame, window: int) -> pd.Series:
    n = returns.shape[1]
    w = np.ones(n) / n
    port_returns = returns.iloc[window:].values @ w
    return pd.Series(port_returns, index=returns.index[window:])


def markowitz_backtest(returns: pd.DataFrame, window: int, rebalance_freq: int = 21,
                        risk_aversion: float = 1.0) -> pd.Series:
    from scipy.optimize import minimize
    n = returns.shape[1]
    port_returns = []
    w = np.ones(n) / n
    idx_range = range(window, len(returns) - 1)
    for i, t in enumerate(idx_range):
        if i % rebalance_freq == 0:
            hist = returns.iloc[t - window:t]
            mu = hist.mean().values
            sigma = hist.cov().values + np.eye(n) * 1e-6

            def neg_utility(weights):
                return -(weights @ mu - (risk_aversion / 2) * weights @ sigma @ weights)

            constraints = [{"type": "eq", "fun": lambda x: np.sum(x) - 1}]
            bounds = [(0.0, 1.0)] * n
            res = minimize(neg_utility, w, method="SLSQP", bounds=bounds, constraints=constraints,
                            options={"maxiter": 200})
            if res.success:
                w = res.x
        port_returns.append(float(returns.iloc[t].values @ w))
    return pd.Series(port_returns, index=returns.index[window:len(returns) - 1])


def buy_and_hold_backtest(prices: pd.DataFrame, start_idx: int) -> pd.Series:
    """Buy & Hold équipondéré (proxy d'indice passif) : capital réparti également
    entre les titres au début de la période de test, sans aucun rééquilibrage.
    Ne nécessite aucune donnée supplémentaire."""
    p = prices.iloc[start_idx:]
    norm = p / p.iloc[0]                 # croissance de chaque titre depuis le début
    port_value = norm.mean(axis=1)       # valeur du portefeuille équipondéré figé
    return port_value.pct_change().dropna()


def sixty_forty_backtest(prices: pd.DataFrame, start_idx: int, start: str, end: str,
                          bond_ticker: str = "AGG") -> pd.Series:
    """Portefeuille 60/40 à mix constant (60% actions équipondérées, 40% obligations),
    rééquilibré quotidiennement. Télécharge un ETF obligataire (AGG par défaut).
    Renvoie None si les données obligataires ne sont pas disponibles."""
    try:
        bond_px = download_price_data([bond_ticker], start, end)
    except Exception as e:
        print(f"  [60/40] données obligataires indisponibles ({e}) — benchmark ignoré.")
        return None
    stock_ret = prices.pct_change().mean(axis=1)          # jambe actions équipondérée
    bond_ret = bond_px.iloc[:, 0].pct_change()            # jambe obligataire
    port = (0.60 * stock_ret + 0.40 * bond_ret).dropna()
    return port[port.index >= prices.index[start_idx]]


# ============================================================
# 5. ENTRAINEMENT PPO
# ============================================================

def train_ppo_agent(prices, indicators, use_kelly, window=50, total_timesteps=100_000,
                     risk_lambda=0.1, seed=42, train_end_idx=None, kelly_mode="renorm"):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    def make_env():
        return PortfolioEnv(prices, indicators, window=window, risk_lambda=risk_lambda,
                             use_kelly=use_kelly, kelly_mode=kelly_mode,
                             start_idx=window, end_idx=train_end_idx)

    env = DummyVecEnv([make_env])
    model = PPO("MlpPolicy", env, verbose=0, seed=seed,
                learning_rate=3e-4, n_steps=2048, batch_size=64,
                n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2)
    model.learn(total_timesteps=total_timesteps)
    return model


def backtest_agent(model, prices, indicators, window, use_kelly, risk_lambda=0.1,
                    start_idx=None, end_idx=None, kelly_mode="renorm"):
    env = PortfolioEnv(prices, indicators, window=window, risk_lambda=risk_lambda,
                        use_kelly=use_kelly, kelly_mode=kelly_mode,
                        start_idx=start_idx or window, end_idx=end_idx)
    obs, _ = env.reset()
    rets, weights_history = [], []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        rets.append(info["net_return"])
        weights_history.append(info["weights"])
        done = terminated or truncated
    idx = prices.index[env.start_idx: env.start_idx + len(rets)]
    returns_series = pd.Series(rets, index=idx)
    weights_df = pd.DataFrame(weights_history, index=idx, columns=prices.columns)
    kelly_hist = pd.Series(env.kelly_fraction_history, index=idx) if use_kelly and env.kelly_fraction_history else None
    return returns_series, weights_df, kelly_hist


# ============================================================
# 6. INDICATEURS DE PERFORMANCE
# ============================================================

@dataclass
class PerformanceReport:
    annual_return: float
    cumulative_return: float
    sharpe: float
    sortino: float
    max_drawdown: float
    var_95: float
    cvar_95: float

    def to_dict(self):
        return {
            "Rendement annuel (%)": round(self.annual_return * 100, 2),
            "Rendement cumulé (%)": round(self.cumulative_return * 100, 2),
            "Ratio de Sharpe": round(self.sharpe, 3),
            "Ratio de Sortino": round(self.sortino, 3),
            "Maximum Drawdown (%)": round(self.max_drawdown * 100, 2),
            "VaR 95% (%)": round(self.var_95 * 100, 2),
            "CVaR 95% (%)": round(self.cvar_95 * 100, 2),
        }


def compute_performance(returns: pd.Series, periods_per_year: int = 252,
                         risk_free_rate: float = 0.0) -> PerformanceReport:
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
    running_max = cum_curve.cummax()
    drawdown = cum_curve / running_max - 1.0
    max_drawdown = drawdown.min()
    var_95 = np.percentile(returns, 5)
    cvar_95 = returns[returns <= var_95].mean()
    return PerformanceReport(annual_return, cumulative_return, sharpe, sortino,
                              max_drawdown, var_95, cvar_95)


def statistical_tests(returns_a: pd.Series, returns_b: pd.Series) -> Dict[str, float]:
    """Tests de significativité sur les rendements journaliers appariés.

    NOTE (v1.1.0) : le test de Diebold-Mariano a été retiré. Tel qu'implémenté,
    il se réduisait à un test sur la moyenne du différentiel de rendements et
    reproduisait donc le t-test apparié, sans apporter d'information nouvelle.
    Un vrai test de Diebold-Mariano compare des différentiels de perte de
    prévision, ce qui sort du cadre de cette étude.
    """
    from scipy import stats
    aligned = pd.concat([returns_a, returns_b], axis=1).dropna()
    a, b = aligned.iloc[:, 0], aligned.iloc[:, 1]
    t_stat, t_p = stats.ttest_rel(a, b)
    try:
        w_stat, w_p = stats.wilcoxon(a, b)
    except ValueError:
        w_stat, w_p = np.nan, np.nan
    return {"t_stat": t_stat, "t_pvalue": t_p,
            "wilcoxon_stat": w_stat, "wilcoxon_pvalue": w_p}


def yearly_returns_table(returns_dict: Dict[str, pd.Series]) -> pd.DataFrame:
    yearly = {}
    for name, r in returns_dict.items():
        yearly[name] = r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1) * 100
    return pd.DataFrame(yearly).round(2)


# ============================================================
# 7. FIGURES
# ============================================================

def generate_figures(returns_dict: Dict[str, pd.Series], weights_rlkelly: pd.DataFrame,
                      kelly_hist: pd.Series, out_dir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 150,
    })
    colors = {"Markowitz": "#8C8C8C", "Equal Weight": "#5B9BD5", "Buy & Hold": "#9467BD",
              "60/40": "#17BECF", "RL": "#ED7D31", "RL-Kelly": "#1F3864", "RL-Kelly-Cash": "#2CA02C"}
    fig_dir = os.path.join(out_dir, "figures")

    # --- Fig 1 : Courbes de rendement cumulé ---
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, r in returns_dict.items():
        cum = (1 + r).cumprod()
        ax.plot(cum.index, cum.values, label=name, color=colors.get(name), linewidth=1.8)
    ax.set_title("Cumulative capital growth (base 1.0)")
    ax.set_ylabel("Portfolio value")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_cumulative_returns.png"), dpi=300)
    plt.close(fig)

    # --- Fig 2 : Drawdown ---
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, r in returns_dict.items():
        cum = (1 + r).cumprod()
        dd = cum / cum.cummax() - 1.0
        ax.fill_between(dd.index, dd.values * 100, 0, alpha=0.15, color=colors.get(name))
        ax.plot(dd.index, dd.values * 100, label=name, color=colors.get(name), linewidth=1.5)
    ax.set_title("Comparative drawdown of strategies")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig2_drawdown.png"), dpi=300)
    plt.close(fig)

    # --- Fig 3 : Sharpe glissant (126 jours ~ 6 mois) ---
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, r in returns_dict.items():
        roll_sharpe = (r.rolling(126).mean() / (r.rolling(126).std() + 1e-9)) * np.sqrt(252)
        ax.plot(roll_sharpe.index, roll_sharpe.values, label=name, color=colors.get(name), linewidth=1.5)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_title("Rolling Sharpe ratio (126-day window)")
    ax.set_ylabel("Annualised Sharpe ratio")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig3_rolling_sharpe.png"), dpi=300)
    plt.close(fig)

    # --- Fig 4 : Heatmap des poids RL-Kelly (top 15 actifs par poids moyen) ---
    if weights_rlkelly is not None and not weights_rlkelly.empty:
        top_assets = weights_rlkelly.mean().sort_values(ascending=False).head(15).index
        sub = weights_rlkelly[top_assets].resample("W").mean().T
        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(sub.values, aspect="auto", cmap="YlGnBu",
                        extent=[0, sub.shape[1], 0, sub.shape[0]])
        ax.set_yticks(np.arange(len(top_assets)) + 0.5)
        ax.set_yticklabels(top_assets[::-1])
        ax.set_xlabel("Time (weeks)")
        ax.set_title("RL-Kelly portfolio weights over time (top 15 assets)")
        fig.colorbar(im, ax=ax, label="Allocated weight")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig4_weights_heatmap_rlkelly.png"), dpi=300)
        plt.close(fig)

    # --- Fig 5 : Fraction de Kelly moyenne dans le temps ---
    if kelly_hist is not None and len(kelly_hist) > 0:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        smoothed = kelly_hist.rolling(21).mean()
        ax.plot(kelly_hist.index, kelly_hist.values, color="#BFBFBF", linewidth=0.7, label="Raw fraction")
        ax.plot(smoothed.index, smoothed.values, color="#1F3864", linewidth=2, label="21-day moving average")
        ax.set_title("Mean Kelly fraction over time (RL-Kelly agent)")
        ax.set_ylabel("Kelly fraction (mean over assets)")
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig5_kelly_fraction.png"), dpi=300)
        plt.close(fig)

    # --- Fig 6 : Barres comparatives des indicateurs clés ---
    perf = {name: compute_performance(r) for name, r in returns_dict.items()}
    metrics = ["Sharpe ratio", "Sortino ratio"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    names = list(perf.keys())
    for ax, metric_key, title in zip(axes, ["sharpe", "sortino"], ["Sharpe ratio", "Sortino ratio"]):
        vals = [getattr(perf[n], metric_key) for n in names]
        bars = ax.bar(names, vals, color=[colors.get(n) for n in names])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9)
    fig.suptitle("Comparison of risk-adjusted performance indicators", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig6_performance_bars.png"), dpi=300)
    plt.close(fig)

    # --- Fig 7 : Zoom sur une période de crise (COVID si présente dans la plage) ---
    fig, ax = plt.subplots(figsize=(10, 5.5))
    any_series = next(iter(returns_dict.values()))
    crisis_start, crisis_end = pd.Timestamp("2020-02-01"), pd.Timestamp("2020-06-30")
    if any_series.index.min() <= crisis_start <= any_series.index.max():
        for name, r in returns_dict.items():
            mask = (r.index >= crisis_start) & (r.index <= crisis_end)
            if mask.sum() > 0:
                cum = (1 + r[mask]).cumprod()
                ax.plot(cum.index, cum.values, label=name, color=colors.get(name), linewidth=1.8)
        ax.set_title("Zoom — Resilience during the COVID-19 crisis (Feb-Jun 2020)")
    else:
        # Fallback : zoom sur la pire période de marché disponible
        bench = list(returns_dict.values())[0]
        roll = bench.rolling(21).sum()
        worst_idx = roll.idxmin()
        start_zoom = worst_idx - pd.Timedelta(days=30)
        end_zoom = worst_idx + pd.Timedelta(days=60)
        for name, r in returns_dict.items():
            mask = (r.index >= start_zoom) & (r.index <= end_zoom)
            if mask.sum() > 0:
                cum = (1 + r[mask]).cumprod()
                ax.plot(cum.index, cum.values, label=name, color=colors.get(name), linewidth=1.8)
        ax.set_title(f"Zoom — High-volatility window ({start_zoom.date()} to {end_zoom.date()})")
    ax.set_ylabel("Portfolio value (rebased)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig7_crisis_zoom.png"), dpi=300)
    plt.close(fig)

    print(f"  7 figures generated in {fig_dir}/")


# ============================================================
# 8. EXPORT DES TABLEAUX
# ============================================================

def export_tables(performance_table: pd.DataFrame, stats_table: pd.DataFrame,
                   yearly_table: pd.DataFrame, out_dir: str):
    tab_dir = os.path.join(out_dir, "tables")

    performance_table.to_csv(os.path.join(tab_dir, "table1_performance_comparison.csv"))
    with open(os.path.join(tab_dir, "table1_performance_comparison.md"), "w") as f:
        f.write("## Table 1 — Performance comparison of the models\n\n")
        f.write(performance_table.to_markdown())

    stats_table.to_csv(os.path.join(tab_dir, "table2_statistical_tests.csv"))
    with open(os.path.join(tab_dir, "table2_statistical_tests.md"), "w") as f:
        f.write("## Table 2 — Statistical tests (RL-Kelly and RL-Kelly-Cash vs. other strategies)\n\n")
        f.write(stats_table.to_markdown())

    yearly_table.to_csv(os.path.join(tab_dir, "table3_yearly_returns.csv"))
    with open(os.path.join(tab_dir, "table3_yearly_returns.md"), "w") as f:
        f.write("## Table 3 — Annual returns by strategy (%)\n\n")
        f.write(yearly_table.to_markdown())

    print(f"  Tables exported (CSV + Markdown) to {tab_dir}/")


# ============================================================
# 9. PIPELINE PRINCIPAL
# ============================================================

def run_full_study(tickers: List[str], start: str, end: str, window: int = 50,
                    total_timesteps: int = 200_000, risk_lambda: float = 0.1,
                    train_ratio: float = 0.7):
    ensure_output_dir()

    print("[1/8] Téléchargement des données S&P 500...")
    prices = download_price_data(tickers, start, end)

    print("[2/8] Calcul des indicateurs techniques...")
    indicators = compute_technical_indicators(prices)

    n = len(prices)
    train_end_idx = int(n * train_ratio)
    print(f"  Split : entraînement jusqu'à l'indice {train_end_idx} ({prices.index[train_end_idx].date()}), "
          f"test au-delà.")

    print("[3/8] Backtest Equal Weight (période de test)...")
    ew_returns_full = equal_weight_backtest(indicators["returns"], window)
    ew_returns = ew_returns_full[ew_returns_full.index >= prices.index[train_end_idx]]

    print("[4/8] Backtest Markowitz (période de test)...")
    mkw_returns_full = markowitz_backtest(indicators["returns"], window)
    mkw_returns = mkw_returns_full[mkw_returns_full.index >= prices.index[train_end_idx]]

    print("[4b/8] Backtest Buy & Hold et 60/40 (période de test)...")
    bh_returns = buy_and_hold_backtest(prices, train_end_idx)
    sf_returns = sixty_forty_backtest(prices, train_end_idx, start, end)

    print("[5/8] Entraînement agent RL (sans Kelly)...")
    model_rl = train_ppo_agent(prices, indicators, use_kelly=False, window=window,
                                total_timesteps=total_timesteps, risk_lambda=risk_lambda,
                                train_end_idx=train_end_idx)
    rl_returns, rl_weights, _ = backtest_agent(model_rl, prices, indicators, window,
                                                use_kelly=False, risk_lambda=risk_lambda,
                                                start_idx=train_end_idx, end_idx=n - 1)

    print("[6/8] Entraînement agent RL-Kelly (renormalisé)...")
    model_rlk = train_ppo_agent(prices, indicators, use_kelly=True, kelly_mode="renorm", window=window,
                                 total_timesteps=total_timesteps, risk_lambda=risk_lambda,
                                 train_end_idx=train_end_idx)
    rlk_returns, rlk_weights, kelly_hist = backtest_agent(model_rlk, prices, indicators, window,
                                                            use_kelly=True, kelly_mode="renorm",
                                                            risk_lambda=risk_lambda,
                                                            start_idx=train_end_idx, end_idx=n - 1)

    print("[6b/8] Entraînement agent RL-Kelly-Cash (poche de liquidité)...")
    model_rlkc = train_ppo_agent(prices, indicators, use_kelly=True, kelly_mode="cash", window=window,
                                  total_timesteps=total_timesteps, risk_lambda=risk_lambda,
                                  train_end_idx=train_end_idx)
    rlkc_returns, rlkc_weights, kelly_hist_cash = backtest_agent(model_rlkc, prices, indicators, window,
                                                                  use_kelly=True, kelly_mode="cash",
                                                                  risk_lambda=risk_lambda,
                                                                  start_idx=train_end_idx, end_idx=n - 1)

    print("[7/8] Calcul des indicateurs de performance et tests statistiques...")
    returns_dict = {"Markowitz": mkw_returns, "Equal Weight": ew_returns,
                     "Buy & Hold": bh_returns,
                     "RL": rl_returns, "RL-Kelly": rlk_returns, "RL-Kelly-Cash": rlkc_returns}
    if sf_returns is not None:
        returns_dict["60/40"] = sf_returns
    perf = {name: compute_performance(r) for name, r in returns_dict.items()}
    performance_table = pd.DataFrame({name: report.to_dict() for name, report in perf.items()})

    stats_results = {}
    for name in ["Markowitz", "Equal Weight", "RL"]:
        stats_results[f"RL-Kelly vs {name}"] = statistical_tests(rlk_returns, returns_dict[name])
    stats_results["RL-Kelly-Cash vs RL"] = statistical_tests(rlkc_returns, rl_returns)
    stats_results["RL-Kelly-Cash vs RL-Kelly"] = statistical_tests(rlkc_returns, rlk_returns)
    stats_table = pd.DataFrame(stats_results).T.round(4)

    yearly_table = yearly_returns_table(returns_dict)

    print("[8/8] Génération des figures et export des tableaux...")
    generate_figures(returns_dict, rlk_weights, kelly_hist, OUTPUT_DIR)
    export_tables(performance_table, stats_table, yearly_table, OUTPUT_DIR)

    summary = {
        "tickers_used": list(prices.columns),
        "n_assets": prices.shape[1],
        "start_date": str(prices.index.min().date()),
        "end_date": str(prices.index.max().date()),
        "n_observations": int(prices.shape[0]),
        "train_end_date": str(prices.index[train_end_idx].date()),
        "test_period": f"{returns_dict['RL-Kelly'].index.min().date()} -> {returns_dict['RL-Kelly'].index.max().date()}",
        "performance_table": performance_table.to_dict(),
        "statistical_tests": {k: {kk: (None if pd.isna(vv) else vv) for kk, vv in v.items()}
                               for k, v in stats_results.items()},
        "hyperparameters": {
            "window": window, "total_timesteps": total_timesteps,
            "risk_lambda": risk_lambda, "train_ratio": train_ratio,
        },
    }
    with open(os.path.join(OUTPUT_DIR, "results_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\n" + "=" * 78)
    print("ETUDE TERMINEE")
    print("=" * 78)
    print(performance_table.to_string())
    print(f"\nTous les résultats sont dans le dossier : {os.path.abspath(OUTPUT_DIR)}/")
    print("  -> figures/  : 7 fichiers PNG (300 dpi)")
    print("  -> tables/   : 3 tableaux en CSV et Markdown")
    print("  -> results_summary.json : résumé complet pour audit")
    print("\nRenvoyez le contenu de ce dossier afin de finaliser l'article.")

    return summary


# ============================================================
# 10. CLI
# ============================================================


# ============================================================
# 11. VERIFICATION DE ROBUSTESSE MULTI-GRAINES
# ============================================================
# Reentraine RL et RL-Kelly sur plusieurs graines aleatoires et reporte la
# moyenne +/- ecart-type des indicateurs sur la periode de test. Produit le
# "Tableau 4" a inserer dans l'article.

_ROB_METRICS = ["Rendement annuel (%)", "Ratio de Sharpe", "Ratio de Sortino", "Maximum Drawdown (%)"]


def _evaluate_one_seed(prices, indicators, n, train_end_idx, window,
                       timesteps, risk_lambda, seed, use_kelly, kelly_mode="renorm"):
    """Entraine un agent (RL / RL-Kelly / RL-Kelly-Cash) avec une graine et renvoie ses indicateurs de test."""
    model = train_ppo_agent(prices, indicators, use_kelly=use_kelly, kelly_mode=kelly_mode, window=window,
                            total_timesteps=timesteps, risk_lambda=risk_lambda,
                            seed=seed, train_end_idx=train_end_idx)
    rets, _, _ = backtest_agent(model, prices, indicators, window, use_kelly=use_kelly, kelly_mode=kelly_mode,
                                risk_lambda=risk_lambda, start_idx=train_end_idx, end_idx=n - 1)
    d = compute_performance(rets).to_dict()
    return {m: d[m] for m in _ROB_METRICS}


def run_robustness(tickers, start, end, window=50, total_timesteps=200_000,
                   risk_lambda=0.1, train_ratio=0.7, seeds=(42, 123, 2024, 7, 99),
                   prices=None, indicators=None):
    """Vérification de robustesse multi-graines. Peut réutiliser des données déjà chargées."""
    ensure_output_dir()
    print("\n" + "=" * 78)
    print("VERIFICATION DE ROBUSTESSE MULTI-GRAINES")
    print("=" * 78)

    if prices is None:
        print("[R1] Téléchargement des données...")
        prices = download_price_data(tickers, start, end)
    if indicators is None:
        print("[R2] Calcul des indicateurs techniques...")
        indicators = compute_technical_indicators(prices)

    n = len(prices)
    train_end_idx = int(n * train_ratio)
    print(f"  {prices.shape[1]} titres, {n} observations, split à l'indice {train_end_idx} "
          f"({prices.index[train_end_idx].date()}).")
    print(f"  Graines : {list(seeds)} | timesteps : {total_timesteps}")
    _VARIANTS = (("RL", False, "renorm"), ("RL-Kelly", True, "renorm"), ("RL-Kelly-Cash", True, "cash"))
    print(f"  ATTENTION : {len(seeds)} graines x {len(_VARIANTS)} agents = {len(seeds)*len(_VARIANTS)} entraînements PPO.")

    records = {lab: [] for lab, _, _ in _VARIANTS}
    for seed in seeds:
        print(f"\n  === Graine {seed} ===")
        for label, use_kelly, kmode in _VARIANTS:
            print(f"    Entraînement {label}...")
            res = _evaluate_one_seed(prices, indicators, n, train_end_idx, window,
                                     total_timesteps, risk_lambda, seed, use_kelly, kelly_mode=kmode)
            res["seed"] = seed
            records[label].append(res)
            print("      " + label + ": " + ", ".join(f"{m}={res[m]}" for m in _ROB_METRICS))

    # Agregation moyenne / ecart-type
    summary = {}
    for label in records:
        df = pd.DataFrame(records[label])
        summary[label] = {
            m: {"mean": round(float(df[m].mean()), 3),
                "std":  round(float(df[m].std(ddof=1)), 3)}
            for m in _ROB_METRICS
        }

    # Tableau 4 (Markdown pret a coller)
    labels = [lab for lab, _, _ in _VARIANTS]
    header = "| Indicateur | " + " | ".join(f"{l} (moy. ± σ)" for l in labels) + " |"
    sep = "|---" * (len(labels) + 1) + "|"
    lines = [f"## Table 4 — Multi-seed robustness (mean +/- std, {len(seeds)} seeds)\n", header, sep]
    for m in _ROB_METRICS:
        cells = " | ".join(f"{summary[l][m]['mean']} ± {summary[l][m]['std']}" for l in labels)
        lines.append(f"| {m} | {cells} |")
    table_md = "\n".join(lines)
    print("\n\n" + table_md + "\n")

    # Exports
    rows = []
    for label in records:
        for rec in records[label]:
            rows.append({"strategy": label, **rec})
    tab_dir = os.path.join(OUTPUT_DIR, "tables")
    os.makedirs(tab_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(tab_dir, "table4_robustness_multiseed.csv"), index=False)
    with open(os.path.join(tab_dir, "table4_robustness_multiseed.md"), "w", encoding="utf-8") as f:
        f.write(table_md)
    with open(os.path.join(OUTPUT_DIR, "robustness_multiseed.json"), "w", encoding="utf-8") as f:
        json.dump({"seeds": list(seeds), "per_seed": records, "summary": summary}, f, indent=2, default=str)
    print(f"  Robustesse exportée : {tab_dir}/table4_robustness_multiseed.(csv|md)")
    print(f"  Détail par graine : {OUTPUT_DIR}/robustness_multiseed.json")
    return summary


# ============================================================
# 12. POINT D'ENTREE UNIQUE (CLI)
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Étude complète RL-Kelly + vérification de robustesse multi-graines (S&P 500).")
    parser.add_argument("--tickers", nargs="+", default=["SPY_TOP50"],
                        help="'SPY_TOP50' pour la liste pré-définie, ou liste de tickers personnalisés.")
    parser.add_argument("--start", type=str, default="2015-01-01")
    parser.add_argument("--end", type=str, default="2025-12-31")
    parser.add_argument("--window", type=int, default=50)
    parser.add_argument("--timesteps", type=int, default=200_000,
                        help="Pas d'entraînement PPO. 200k = qualité correcte. 50k pour un test rapide.")
    parser.add_argument("--risk-lambda", type=float, default=0.1)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--mode", choices=["study", "robustness", "both"], default="both",
                        help="study = figures+tableaux ; robustness = multi-graines ; both = les deux.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024, 7, 99],
                        help="Graines aléatoires pour la vérification de robustesse.")
    args = parser.parse_args()

    tickers = SPY_TOP50 if args.tickers == ["SPY_TOP50"] else args.tickers

    if args.mode in ("study", "both"):
        run_full_study(
            tickers=tickers, start=args.start, end=args.end, window=args.window,
            total_timesteps=args.timesteps, risk_lambda=args.risk_lambda,
            train_ratio=args.train_ratio,
        )

    if args.mode in ("robustness", "both"):
        run_robustness(
            tickers=tickers, start=args.start, end=args.end, window=args.window,
            total_timesteps=args.timesteps, risk_lambda=args.risk_lambda,
            train_ratio=args.train_ratio, seeds=tuple(args.seeds),
        )
