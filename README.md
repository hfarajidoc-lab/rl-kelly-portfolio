# RL-Kelly Portfolio Optimization

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20802108.svg)](https://doi.org/10.5281/zenodo.20802108)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code reproduisant l'étude **« Does the Kelly Criterion Improve Reinforcement Learning Portfolio Management? Evidence from the S&P 500 Market »** (Faraji & El Kabbouri, 2026).

Un agent d'apprentissage par renforcement (PPO) gère dynamiquement un portefeuille de 50 grandes capitalisations du S&P 500. Il est comparé à Markowitz, à l'Equal Weight, à deux benchmarks passifs (Buy & Hold, 60/40) et à **deux intégrations du critère de Kelly** : une forme *renormalisée* (RL-Kelly) et une forme *à poche de liquidité* (RL-Kelly-Cash). L'évaluation est strictement hors échantillon, avec une vérification de robustesse multi-graines.

## Principaux résultats

- Les agents **RL surclassent nettement** Markowitz, Equal Weight et les benchmarks passifs en performance ajustée au risque.
- **Aucune des deux intégrations du critère de Kelly n'améliore l'agent RL**, pour des raisons distinctes :
  - *renormalisée* : la mise à somme unitaire des poids neutralise le mécanisme de dimensionnement du capital ;
  - *poche de liquidité* : les fractions de Kelly estimées par actif à fréquence journalière sont trop faibles (~0,03–0,05), si bien que le portefeuille reste quasi entièrement en liquidité — au point qu'un simple Buy & Hold le domine.
- Ces conclusions sont **robustes sur 5 graines aléatoires** indépendantes.

Résultats d'un run représentatif (période de test 2022-09 → 2025-12) :

| Indicateur | Markowitz | Equal Weight | Buy & Hold | 60/40 | RL | RL-Kelly | RL-Kelly-Cash |
|---|---|---|---|---|---|---|---|
| Rendement annuel (%) | 46,60 | 18,35 | 23,01 | 13,49 | 83,65 | 52,54 | 0,62 |
| Ratio de Sharpe | 1,133 | 1,209 | 1,347 | 1,341 | 3,445 | 2,538 | 0,932 |
| Max Drawdown (%) | −41,50 | −16,65 | −18,80 | −9,52 | −10,99 | −12,85 | −0,55 |

> Note : les ratios élevés reflètent en partie un biais de survie (titres choisis a posteriori). Les benchmarks passifs partagent ce biais, ce qui rend la comparaison honnête *à biais égal*, sans le corriger. Voir la section *Limites* de l'article.

## Structure du dépôt

```
rl-kelly-portfolio/
├── rl_kelly_study.py      # Script principal : étude complète + robustesse multi-graines
├── benchmarks_only.py     # Benchmarks passifs seuls (Buy & Hold, 60/40) — quelques secondes
├── requirements.txt       # Dépendances Python
├── README.md
├── LICENSE                # MIT
├── CITATION.cff           # Métadonnées de citation
└── .gitignore
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10+ recommandé. Une connexion internet est nécessaire (téléchargement des prix via Yahoo Finance).

## Utilisation

```bash
# Étude complète (figures + tableaux) ET robustesse multi-graines
python rl_kelly_study.py

# Étude seule (5 stratégies + 2 benchmarks, figures + tableaux 1 à 3)
python rl_kelly_study.py --mode study

# Robustesse seule (RL, RL-Kelly, RL-Kelly-Cash sur 5 graines)
python rl_kelly_study.py --mode robustness --seeds 42 123 2024 7 99

# Essai rapide (entraînement plus court)
python rl_kelly_study.py --timesteps 50000

# Benchmarks passifs uniquement (aucun entraînement RL, quelques secondes)
python benchmarks_only.py
```

Principales options : `--tickers` (`SPY_TOP50` par défaut), `--start`, `--end`, `--window`, `--timesteps`, `--risk-lambda`, `--train-ratio`, `--mode {study,robustness,both}`, `--seeds`.

> `--mode both` lance 4 entraînements PPO pour l'étude + 15 pour la robustesse (5 graines × 3 agents). Comptez ~2 à 5 h sur CPU à 200 000 pas.

## Sorties

Un dossier `study_output/` est créé :

```
study_output/
├── figures/          # 7 figures PNG (300 dpi, libellés en anglais)
├── tables/           # Tableaux 1 à 4 en CSV et Markdown
└── results_summary.json
```

## Tests statistiques

Les comparaisons entre stratégies reposent sur le **t-test apparié** et le **test de Wilcoxon** appliqués aux rendements journaliers de la période de test.

> Changement en v1.1.0 : le test de Diebold-Mariano a été **retiré**. Tel qu'implémenté, il se réduisait à un test sur la moyenne du différentiel de rendements et reproduisait donc le t-test apparié. Un véritable test de Diebold-Mariano compare des différentiels de *perte de prévision*, ce qui dépasse le cadre de cette étude.

## Reproductibilité

L'algorithme PPO n'est pas parfaitement déterministe d'une exécution à l'autre, même à graine fixée. Les indicateurs d'un run individuel peuvent donc varier de quelques pour cent ; la synthèse multi-graines (Tableau 4) constitue le résultat de référence. Les benchmarks passifs, eux, sont entièrement déterministes.

## Données et limites

Univers : 50 grandes capitalisations du S&P 500 (liste `SPY_TOP50` dans le script). Cette sélection, faite a posteriori, introduit un **biais de survie** qui surestime les rendements de toutes les stratégies. Pour des conclusions robustes, utiliser un univers reconstitué en date (*point-in-time*). Autres limites : période de test sans crise majeure, taux sans risque fixé à 0, coûts de transaction forfaitaires (0,1 %), absence de contraintes de liquidité, d'impact de marché et de slippage.

## Citation

Si vous utilisez ce code, merci de citer (voir `CITATION.cff`) :

> Faraji, H., & El Kabbouri, M. (2026). *RL-Kelly Portfolio Optimization* (v1.1.0) [Code]. Zenodo. https://doi.org/10.5281/zenodo.20802108

## Licence

Distribué sous licence MIT (voir `LICENSE`).
