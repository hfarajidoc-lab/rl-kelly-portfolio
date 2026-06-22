# RL-Kelly Portfolio Optimization

Code reproduisant l'étude **« Does the Kelly Criterion Improve Reinforcement Learning Portfolio Management? Evidence from the S&P 500 Market »** (Hicham Faraji, 2026).

Un agent d'apprentissage par renforcement (PPO) gère dynamiquement un portefeuille de 50 grandes capitalisations du S&P 500. Il est comparé à Markowitz, à l'Equal Weight et à **deux intégrations du critère de Kelly** : une forme *renormalisée* (RL-Kelly) et une forme *à poche de liquidité* (RL-Kelly-Cash). L'évaluation est strictement hors échantillon, avec une vérification de robustesse multi-graines.

## Principaux résultats

- Les agents **RL surclassent nettement** Markowitz et Equal Weight en performance ajustée au risque.
- **Aucune des deux intégrations du critère de Kelly n'améliore l'agent RL**, pour des raisons distinctes :
  - *renormalisée* : la mise à somme unitaire des poids neutralise le mécanisme de dimensionnement du capital ;
  - *poche de liquidité* : les fractions de Kelly estimées par actif à fréquence journalière sont trop faibles (~0,03–0,05), si bien que le portefeuille reste quasi entièrement en liquidité.
- Ces conclusions sont **robustes sur 5 graines aléatoires** indépendantes.

Résultats d'un run représentatif (période de test 2022-09 → 2025-12) :

| Indicateur | Markowitz | Equal Weight | RL | RL-Kelly | RL-Kelly-Cash |
|---|---|---|---|---|---|
| Rendement annuel (%) | 46,6 | 18,4 | 79,8 | 55,3 | 0,7 |
| Ratio de Sharpe | 1,13 | 1,21 | 3,33 | 2,55 | 1,04 |
| Max Drawdown (%) | −41,5 | −16,7 | −10,9 | −12,8 | −0,5 |

> Note : les ratios élevés reflètent en partie un biais de sélection de l'univers (titres choisis a posteriori). Voir la section *Limites* de l'article.

## Structure du dépôt

```
rl-kelly-portfolio/
├── rl_kelly_study.py     # Script unique : étude complète + robustesse multi-graines
├── requirements.txt      # Dépendances Python
├── README.md
├── LICENSE               # MIT
├── CITATION.cff          # Métadonnées de citation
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

# Étude seule (5 stratégies, figures + tableaux 1 à 3)
python rl_kelly_study.py --mode study

# Robustesse seule (RL, RL-Kelly, RL-Kelly-Cash sur 5 graines)
python rl_kelly_study.py --mode robustness --seeds 42 123 2024 7 99

# Essai rapide (entraînement plus court)
python rl_kelly_study.py --timesteps 50000
```

Principales options : `--tickers` (`SPY_TOP50` par défaut, ou une liste personnalisée), `--start`, `--end`, `--window`, `--timesteps`, `--risk-lambda`, `--train-ratio`, `--mode {study,robustness,both}`, `--seeds`.

> `--mode both` lance 4 entraînements PPO pour l'étude + 15 pour la robustesse (5 graines × 3 agents). Comptez ~2 à 5 h sur CPU à 200 000 pas.

## Sorties

Un dossier `study_output/` est créé :

```
study_output/
├── figures/          # 7 figures PNG (300 dpi)
├── tables/           # Tableaux 1 à 4 en CSV et Markdown
└── results_summary.json
```

## Reproductibilité

L'algorithme PPO n'est pas parfaitement déterministe d'une exécution à l'autre, même à graine fixée (non-déterminisme des bibliothèques de calcul et de l'échantillonnage de l'environnement). Les indicateurs d'un run individuel peuvent donc varier de quelques pour cent ; la synthèse multi-graines (Tableau 4) constitue le résultat de référence.

## Données et limites

Univers : 50 grandes capitalisations du S&P 500 (liste `SPY_TOP50` dans le script). Cette sélection, faite a posteriori, introduit un **biais de survie** qui surestime les rendements de toutes les stratégies. Pour des conclusions robustes, utiliser un univers reconstitué en date (*point-in-time*). Autres limites : période de test sans crise majeure, taux sans risque fixé à 0, coûts de transaction forfaitaires (0,1 %).

## Citation

Si vous utilisez ce code, merci de citer (voir `CITATION.cff`) :

> Faraji, H. (2026). *RL-Kelly Portfolio Optimization* (v1.0.0) [Code]. GitHub. https://github.com/USERNAME/rl-kelly-portfolio

## Licence

Distribué sous licence MIT (voir `LICENSE`).
