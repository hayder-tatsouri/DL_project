# Prédire la direction du S&P 500 par deep learning


> **Question :** à partir des derniers jours de cotation, un réseau de neurones (LSTM, GRU, CNN 1D, CNN-LSTM) peut-il prédire si le S&P 500 va **monter ou baisser le lendemain**, et mieux qu'un modèle très simple ?
>
> **Réponse trouvée : non.** Avec un protocole rigoureux (sans fuite de données, walk-forward, frais de transaction), aucun modèle ne fait mieux que le hasard (AUC ≈ 0,5) et aucune stratégie ne bat le simple « acheter et garder ». C'est un résultat négatif, attendu pour une prédiction journalière, et analysé en détail dans le rapport.

📄 **Rapport complet (en français) : [`report/rapport.md`](report/rapport.md)**

---

## 1. En bref : ce qui a été fait

| Étape | Contenu |
|---|---|
| **Données** | S&P 500 (`^GSPC`), 2010-2024, 3 774 jours, via Yahoo Finance. Trois autres actifs (CAC 40, Apple, Bitcoin) pour tester la robustesse. |
| **Features** | 18 variables **causales** (rendements, moyennes mobiles, MACD, RSI, momentum, volatilité, Bollinger, volume, calendrier). |
| **Fenêtrage** | Exemples de forme `(N, T, F)` : `T` jours passés, `F` variables par jour, `N = L − T − h + 1`. |
| **Modèles** | LSTM, GRU, CNN 1D, CNN-LSTM (PyTorch), 5 graines chacun. |
| **Baselines** | Classe majoritaire, persistance du signe, régression logistique, forêt aléatoire. |
| **Évaluation** | Accuracy, balanced accuracy, précision, rappel, F1, **AUC** avec intervalle de confiance bootstrap. |
| **Protocole** | Split chronologique **et** walk-forward à fenêtre croissante (8 plis annuels, 2017 à 2024). |
| **Finance** | Backtest long/flat avec 0,1 % de frais : rendement annualisé, Sharpe, drawdown, nombre de trades, comparé au Buy & Hold. |
| **Analyses** | Choix de `T`, ablations, calme vs forte volatilité, importance par permutation, K-fold aléatoire (faux protocole), autres actifs. |

## 2. Résultats principaux

AUC : 0,5 = hasard, 1 = parfait.

| Modèle | AUC test 2022-24 | AUC walk-forward 2017-24 | Sharpe walk-forward |
|---|---|---|---|
| LSTM | 0,483 | 0,492 | 0,34 |
| GRU | 0,488 | 0,487 | 0,20 |
| CNN 1D | 0,462 | 0,485 | 0,28 |
| CNN-LSTM | 0,483 | 0,489 | 0,10 |
| Régression logistique | 0,477 | 0,480 | −0,29 |
| Forêt aléatoire | 0,479 | 0,486 | −0,15 |
| **Buy & Hold** | - | - | **0,74** |

- Tous les intervalles de confiance à 95 % de l'AUC contiennent 0,5 (détail et exception expliquée dans le rapport, §6).
- Les réseaux ne battent pas la régression logistique.
- Les stratégies qui tradent souvent perdent à cause des frais.
- Aucune variable d'entrée n'a d'importance réelle (importance par permutation ≈ 0).

<p align="center">
  <img src="report/figures/equity_wf.png" width="640" alt="Courbes de capital du backtest walk-forward">
</p>

*Courbes de capital (walk-forward 2017-2024) : le Buy & Hold (noir) domine tous les modèles.*

## 3. Pourquoi le protocole est le point important

En finance, un modèle peut sembler excellent par erreur. Ce projet applique les règles du cours pour l'éviter :

| Règle | Comment elle est appliquée | Vérifié par |
|---|---|---|
| Pas de mélange du temps | Split chronologique ; walk-forward ; jamais de K-fold aléatoire (sauf pour montrer que c'est faux) | `test_splits_are_chronological` |
| Pas de fuite par le futur | Features causales : la valeur à `t` n'utilise que `≤ t`. Pas de moyenne centrée, pas de `bfill` | `test_features_are_causal` |
| Pas de fuite par le scaler | `StandardScaler` ajusté sur le **train seulement** (réajusté à chaque pli) | `test_scaler_fit_on_train_only` |
| Test intouché | `T` choisi sur la validation ; le test n'est lu qu'après | revue du code (`run_all.py`) |
| Comparer à une baseline | 4 baselines, mêmes données, mêmes métriques | tableaux du rapport |
| Réalisme financier | Frais de 0,1 %, signal à la clôture de `t`, position le jour `t+1` | `backtest.py` |
| Variabilité des réseaux | 5 graines par modèle, moyenne ± écart-type | tableaux du rapport |

## 4. Reproduire les résultats

**Prérequis :** Python 3.10+, CPU suffisant, internet pour la première exécution (sinon les CSV de `data/` sont utilisés).

```powershell
pip install -r requirements.txt
pytest -q                              # 7 tests anti-fuite et de cohérence (quelques secondes)
python -m src.run_all                  # tout reproduire : environ 20 minutes sur 12 cœurs
```

Pour une seule étape : `python -m src.run_all --stage <nom>` avec `<nom>` parmi `eda`, `select`, `wf`, `ablation`, `kfold`, `robust`, `perm`, `report`.

- Les résultats bruts (`report/results/*.pkl`) ne sont **pas** versionnés ; ils sont régénérés par `run_all`. L'étape `report` en a besoin : lancer d'abord les étapes qui les produisent (ou `run_all` en entier).
- Les tableaux (`.csv` et `.md`) et les figures de `report/` **sont** versionnés : on peut lire les résultats sans rien relancer.
- Les graines sont fixées, mais PyTorch sur CPU peut donner de très légères différences selon la machine.

## 5. Organisation du dépôt

```
README.md                ce fichier
requirements.txt         dépendances
data/                    CSV des 4 actifs (cache Yahoo Finance, 2010-2024)
src/
  data.py                téléchargement, nettoyage (ffill seulement)
  features.py            18 features causales, sélection par corrélation (train seulement)
  windows.py             fenêtrage (N, T, F)
  models.py              LSTM, GRU, CNN1D, CNN-LSTM
  train.py               entraînement : perte BCE, Adam, arrêt anticipé
  evaluate.py            métriques, IC bootstrap, baselines
  backtest.py            stratégie long/flat, frais, Sharpe, drawdown
  experiments.py         préparation des données (scaler sans fuite, masques temporels)
  eda.py                 analyse exploratoire
  run_all.py             point d'entrée : lance toutes les expériences
  report.py              produit les tableaux et figures
tests/test_pipeline.py   7 tests (formule de N, causalité, scaler, split)
notebooks/               01_eda, 02_features, 03_baselines, 04_models, 05_backtest (déjà exécutés)
report/
  rapport.md             rapport complet en français
  figures/               graphiques
  results/               tableaux CSV et Markdown
```

## 6. Par où commencer pour lire le travail

1. **[`report/rapport.md`](report/rapport.md)** : problème, méthode, résultats et discussion.
2. **`notebooks/`** : les résultats affichés (tableaux et figures), dans l'ordre 01 → 05.
3. **`src/run_all.py`** : le fil des expériences ; **`src/experiments.py`** : la préparation des données sans fuite.
4. **`tests/test_pipeline.py`** : les garanties anti-fuite.

## 7. Limites

- Une seule période de test principale (2022-2024) et un seul actif principal ; les autres actifs sont indicatifs.
- Seule la longueur de fenêtre `T` est optimisée ; les autres hyperparamètres (couches, dropout, taux d'apprentissage) sont fixes.
- `T` est choisi sur 2020-2021, qui recouvre deux plis du walk-forward.
- Pas de test statistique formel de comparaison entre modèles (Diebold-Mariano, DeLong).
- Le K-fold aléatoire n'a pas gonflé les scores ici, faute de signal à exploiter ; son danger sur une cible plus persistante n'a pas été testé.

Détail complet dans le rapport, §9.

## 8. Technologies

Python, PyTorch, scikit-learn, pandas, statsmodels (test ADF), matplotlib, yfinance, pytest.
