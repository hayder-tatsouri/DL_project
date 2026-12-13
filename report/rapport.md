# Prédiction de la direction journalière du S&P 500 par deep learning

**LSTM, GRU, CNN 1D et CNN-LSTM comparés à des baselines, avec évaluation statistique et financière**

*Cours : Deep Learning appliqué à la finance (ENSI). Tous les chiffres ci-dessous proviennent des fichiers de `report/results/` produits par `python -m src.run_all`.*

---

## Résumé

On cherche à prédire si le S&P 500 monte ou baisse le lendemain, à partir des 10 à 60 derniers jours.
Quatre réseaux (LSTM, GRU, CNN 1D, CNN-LSTM) sont comparés à quatre baselines (classe majoritaire, persistance du signe, régression logistique, forêt aléatoire), avec un protocole sans fuite de données (split chronologique, scaler ajusté sur le train, walk-forward).

**Résultat principal : aucun modèle ne montre un pouvoir prédictif détectable.**
L'AUC est comprise entre 0,46 et 0,49 sur le test 2022-2024 et entre 0,48 et 0,49 en walk-forward 2017-2024. Tous les intervalles de confiance à 95 % contiennent 0,5 (sauf la baseline « classe majoritaire » en walk-forward, un artefact expliqué plus bas). En backtest avec frais, aucune stratégie ne bat le Buy & Hold.
Ce résultat est cohérent avec la quasi-efficience du marché pour une prédiction journalière de la direction. Il ne prouve pas qu'aucun signal n'existe, seulement que ces modèles, sur ces données, n'en ont pas trouvé.

---

## 1. Problème

- **Tâche :** classification binaire. À partir des $T$ derniers jours, prédire $y_{t+1}=1$ si le rendement du lendemain est positif, sinon $0$ (horizon $h=1$).
- **Hypothèse testée :** un modèle de deep learning bat-il des baselines simples, après frais de transaction ?
- **Métrique principale :** l'AUC, car les classes sont presque équilibrées mais l'accuracy est trompeuse (la classe majoritaire donne 51,4 % à 54,7 % selon la période).

## 2. Données et analyse exploratoire

- **Source :** Yahoo Finance (`yfinance`), indice S&P 500 (`^GSPC`), du 2010-01-04 au 2024-12-31, soit **3774 jours** (environ $15\times252$). Après la période de chauffe des indicateurs, il reste 3744 lignes.
- **Stationnarité (test ADF) :** le prix n'est **pas** stationnaire (p = 0,997), ni le log-prix (p = 0,92). Le rendement log **l'est** (p ≈ 6·10⁻²⁵). On travaille donc sur les rendements.
- **Queues épaisses :** kurtosis en excès de 13,2, asymétrie de −0,73, pire jour le 2020-03-16 (−12,77 %), 58 jours à plus de 3σ. Ces valeurs extrêmes sont **réelles** (krach du Covid) et sont **conservées**.
- **Classes :** taux de hausse du lendemain = 54,4 % (global), 54,8 % (train), 57,0 % (validation), 51,4 % (test). Le taux change d'une période à l'autre : c'est un petit exemple de *distribution shift*.

Figures : `figures/eda_prix_volatilite.png`, `eda_hist_rendements.png`, `eda_correlation.png`.

## 3. Prétraitement et features (toutes causales)

Valeurs manquantes : `ffill` seulement (jamais `bfill` ni interpolation, qui utiliseraient le futur).

18 features, chacune calculée à la date $t$ avec des données $\le t$ uniquement :

| Famille | Features |
|---|---|
| Rendements | $r_t$ et retards $r_{t-1},\dots,r_{t-4}$ |
| Tendance | $P_t/MA_5-1$, $P_t/MA_{20}-1$, MACD normalisé $(EMA_{12}-EMA_{26})/P_t$ |
| Momentum | RSI(14), momentum 10 jours |
| Risque | volatilité glissante 20 jours, largeur des bandes de Bollinger |
| Volume | variation du log-volume, volume / moyenne 20 jours |
| Calendrier | jour de la semaine et mois en sin/cos |

*Choix de conception :* les moyennes mobiles sont exprimées en **ratios** au prix (et non en niveaux), pour qu'elles soient stationnaires.

**Sélection par corrélation :** on retire les features avec $|corr|>0{,}9$, en calculant la corrélation **uniquement sur les lignes avant 2017** (la période d'entraînement la plus courte de tous les protocoles). Résultat : aucune feature retirée, les 18 sont conservées.

**Test de causalité** (`tests/test_pipeline.py`) : on supprime toutes les données après un jour $t$ et on vérifie que les features à $t$ ne changent pas. Le test passe pour les 18 features.

## 4. Méthodologie anti-fuite

1. **Fenêtrage :** $X\in\mathbb{R}^{N\times T\times F}$ avec $N=L-T-h+1$ (formule vérifiée par un test, y compris l'exemple $L=8,\ T=3,\ h=1\Rightarrow N=5$).
2. **Split chronologique, selon la date de la cible :** train = cibles avant 2020 ; validation = 2020-2021 ; test = 2022-2024. Aucun mélange.
3. **Scaler :** `StandardScaler` ajusté (`fit`) sur les lignes du train **uniquement**, puis appliqué à la validation et au test (un test le vérifie).
4. **Hyperparamètres choisis sur la validation seulement.** Le test n'est lu qu'après le choix.
5. **Walk-forward à fenêtre croissante, 8 plis annuels (2017 à 2024) :** pour chaque année $Y$, entraînement sur toutes les cibles avant le 1er janvier $Y$, test sur l'année $Y$. Le scaler est **réajusté à chaque pli**. L'arrêt anticipé utilise les 15 % les plus récents du train.
6. Signal calculé à la clôture de $t$, position tenue le jour $t+1$.

## 5. Modèles et baselines

**Baselines** (même split, mêmes métriques) :

| Baseline | Principe |
|---|---|
| Majority | prédit toujours la classe majoritaire du train |
| SignPersistence | demain = signe d'aujourd'hui |
| LogReg | régression logistique sur les features du jour $t$ |
| RandomForest | 200 arbres, profondeur 5, sur les features du jour $t$ |

**Réseaux (PyTorch) :**

| Modèle | Architecture |
|---|---|
| LSTM | LSTM(64) → dropout 0,3 → LSTM(32) → dropout 0,3 → Dense(1) |
| GRU | même structure avec des GRU |
| CNN1D | Conv1D(32,k=3) → MaxPool → Conv1D(64,k=3) → moyenne globale → Dense(1) |
| CNN-LSTM | Conv1D(32,k=3) → LSTM(32) → Dense(1) |

Entraînement : perte BCE avec `pos_weight` (équilibre des classes), Adam (lr = 10⁻³, L2 = 10⁻⁵), batch 64, jusqu'à 100 epochs, **arrêt anticipé** (patience 10) sur la perte de validation, écrêtage des gradients. **5 seeds** par configuration ; on rapporte la moyenne ± l'écart-type.

**Choix de $T$** (AUC de validation, moyenne sur 5 seeds, `figures/choix_T.png`) : tous les AUC de validation sont entre 0,47 et 0,51, donc le choix de $T$ est peu informatif. Le meilleur $T$ est 60 pour les quatre modèles.

| Modèle | $T=10$ | $T=20$ | $T=30$ | $T=60$ |
|---|---|---|---|---|
| LSTM | 0,490 | 0,499 | 0,496 | **0,508** |
| GRU | 0,485 | 0,484 | 0,485 | **0,494** |
| CNN1D | 0,471 | 0,476 | 0,479 | **0,499** |
| CNN-LSTM | 0,486 | 0,499 | 0,500 | **0,502** |

## 6. Résultats statistiques

### 6.1 Test fixe 2022-2024 (753 jours, 51,4 % de hausses)

| Modèle | Accuracy | Balanced acc. | F1 | AUC (5 seeds) | IC 95 % de l'AUC (ensemble) |
|---|---|---|---|---|---|
| LSTM | 0,490 ± 0,005 | 0,488 | 0,519 | 0,483 ± 0,011 | [0,449 ; 0,523] |
| GRU | 0,496 ± 0,011 | 0,494 | 0,526 | 0,488 ± 0,008 | [0,449 ; 0,529] |
| CNN1D | 0,495 ± 0,018 | 0,486 | 0,612 | 0,462 ± 0,010 | [0,425 ; 0,500] |
| CNN-LSTM | 0,490 ± 0,013 | 0,488 | 0,518 | 0,483 ± 0,012 | [0,443 ; 0,520] |
| Majority | 0,515 | 0,500 | 0,680 | 0,500 | - |
| SignPersistence | 0,495 | 0,495 | 0,510 | 0,495 | [0,457 ; 0,521] |
| LogReg | 0,481 | 0,480 | 0,506 | 0,477 | [0,440 ; 0,521] |
| RandomForest | 0,502 | 0,497 | 0,576 | 0,479 | [0,444 ; 0,519] |

Lecture :
- Aucun modèle ne dépasse 0,5. Les AUC sont tous dans le bruit ; l'intervalle de CNN1D se termine exactement à 0,500.
- **Le F1 de CNN1D (0,612) est trompeur** : ce modèle prédit « hausse » presque tout le temps (rappel 0,80 ; matrice de confusion : 337 vrais positifs et 322 faux positifs pour 43 vrais négatifs). Un F1 élevé vient d'un rappel élevé sur la classe majoritaire, pas d'un signal. Même effet, en plus extrême, pour « Majority » (F1 = 0,68, AUC = 0,5).
- Les réseaux ne font pas mieux que la régression logistique.

### 6.2 Walk-forward 2017-2024 (8 plis, 2012 jours)

| Modèle | AUC groupée (5 seeds) | IC 95 % (ensemble) | AUC moyenne par pli | plis avec AUC > 0,5 |
|---|---|---|---|---|
| LSTM | 0,492 ± 0,002 | [0,469 ; 0,515] | 0,517 | 6 sur 8 |
| GRU | 0,487 ± 0,004 | [0,465 ; 0,508] | 0,512 | 7 sur 8 |
| CNN1D | 0,485 ± 0,008 | [0,461 ; 0,504] | 0,508 | 6 sur 8 |
| CNN-LSTM | 0,489 ± 0,006 | [0,460 ; 0,509] | 0,513 | 6 sur 8 |
| SignPersistence | 0,481 | [0,463 ; 0,501] | 0,477 | 1 sur 8 |
| LogReg | 0,480 | [0,457 ; 0,508] | 0,493 | 3 sur 8 |
| RandomForest | 0,486 | [0,460 ; 0,511] | 0,496 | 3 sur 8 |

Points d'attention :
- **L'AUC groupée est plus basse que l'AUC moyenne par pli** (par exemple LSTM : 0,492 contre 0,517). En groupant les 8 plis, on compare des probabilités issues de modèles différents, dont le niveau moyen dérive d'un pli à l'autre, ce qui dégrade l'AUC groupée. L'AUC par pli est plus juste pour juger le classement, mais chaque pli n'a que ~250 jours, donc l'erreur type d'un AUC par pli est d'environ 0,035.
- Les réseaux ont une AUC par pli un peu au-dessus de 0,5 en moyenne (0,508 à 0,517) et de 6 à 7 plis sur 8 au-dessus de 0,5, ce qui est un indice faible, mais l'écart-type entre plis (0,02 à 0,03) est du même ordre que l'écart à 0,5. **On ne peut pas conclure à un signal.**
- **Artefact « Majority » :** son AUC groupée (0,466, seul IC excluant 0,5) vient du fait que sa probabilité constante (le taux de hausse du train) change d'un pli à l'autre. Dans chaque pli, son AUC vaut exactement 0,5.

### 6.3 Stabilité par pli (AUC par année de test)

| Modèle | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|---|---|
| LSTM | 0,515 | 0,507 | 0,552 | 0,487 | 0,518 | 0,544 | 0,493 | 0,520 |
| GRU | 0,516 | 0,502 | 0,559 | 0,454 | 0,514 | 0,543 | 0,511 | 0,500 |
| CNN1D | 0,477 | 0,516 | 0,547 | 0,502 | 0,492 | 0,526 | 0,504 | 0,501 |
| CNN-LSTM | 0,510 | 0,503 | 0,569 | 0,465 | 0,515 | 0,532 | 0,498 | 0,508 |

L'année 2019 est favorable à tous les réseaux et 2020 (krach Covid) défavorable : la performance dépend beaucoup de la période. Remarque honnête : $T$ a été choisi sur la validation 2020-2021, qui recouvre les plis 2020 et 2021 du walk-forward ; ces deux plis ne sont donc pas strictement hors échantillon pour ce choix.

### 6.4 Calme contre forte volatilité (walk-forward, descriptif)

Seuil : médiane de la volatilité 20 jours avant 2017. Pour les réseaux, l'AUC en régime calme est de 0,502 à 0,512 et en forte volatilité de 0,482 à 0,502 (`table_regimes.csv`). L'écart est faible et non significatif, mais la tendance (un peu moins bien en forte volatilité) va dans le sens d'un changement de régime défavorable.

## 7. Résultats financiers (backtest)

Stratégie long/flat : investi si $\hat p>0{,}5$, sinon en liquidités, **frais de 0,1 % à chaque changement de position**, taux sans risque = 0, Sharpe annualisé avec $\sqrt{252}$. Les résultats « ens. » utilisent la probabilité moyenne des 5 seeds.

**Test 2022-2024**

| Stratégie | Rendement annualisé | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|
| LSTM | 0,56 % | 0,11 | −29,4 % | 47 |
| GRU | 3,31 % | 0,29 | −29,1 % | 87 |
| CNN1D | 6,46 % | 0,46 | −25,4 % | 9 |
| CNN-LSTM | −3,04 % | −0,12 | −30,5 % | 87 |
| LogReg | −4,81 % | −0,27 | −18,6 % | 243 |
| **Buy & Hold** | **7,29 %** | **0,49** | −25,4 % | 1 |

**Walk-forward 2017-2024**

| Stratégie | Rendement annualisé | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|
| LSTM | 4,34 % | 0,34 | −31,2 % | 131 |
| GRU | 1,90 % | 0,20 | −33,9 % | 163 |
| CNN1D | 3,40 % | 0,28 | −33,9 % | 24 |
| CNN-LSTM | 0,24 % | 0,10 | −34,2 % | 218 |
| LogReg | −5,45 % | −0,29 | −40,3 % | 755 |
| **Buy & Hold** | **12,86 %** | **0,74** | −33,9 % | 1 |

Lecture : **aucune stratégie ne bat le Buy & Hold**. Le CNN1D en test (Sharpe 0,46, proche de 0,49) n'est pas un succès : avec seulement 9 trades, il est investi presque tout le temps, c'est-à-dire qu'il imite le Buy & Hold. Les stratégies qui tradent souvent (persistance du signe : 380 à 1034 trades) sont détruites par les frais. Courbes de capital : `figures/equity_split.png` et `equity_wf.png`.

## 8. Analyses complémentaires

**Ablations** (split fixe, 3 seeds, AUC test) :

| Variante | LSTM | CNN1D |
|---|---|---|
| Toutes les features (référence) | 0,483 ± 0,011 | 0,462 ± 0,010 |
| Sans indicateurs techniques | 0,487 ± 0,009 | 0,468 ± 0,013 |
| Winsorisation 1-99 % | 0,486 ± 0,012 | 0,476 ± 0,009 |

Les indicateurs techniques n'apportent rien (retirés, l'AUC ne baisse pas). La winsorisation ne change rien de significatif.

**Importance par permutation** (LSTM, seed 0, test) : l'AUC de base de ce modèle est 0,469, et la plus grande baisse d'AUC en permutant une feature est de 0,006 (`ret_l2`), du même ordre que l'écart-type (0,006). Certaines features ont même une « importance » négative. **Aucune feature n'est réellement utilisée de façon utile** (`figures/importance_permutation.png`).

**K-fold aléatoire (faux protocole) contre walk-forward** (AUC) :

| Modèle | K-fold aléatoire | Walk-forward | Test 2022-24 |
|---|---|---|---|
| LSTM | 0,461 ± 0,033 | 0,492 | 0,485 |
| CNN1D | 0,462 ± 0,029 | 0,483 | 0,462 |
| LogReg | 0,479 ± 0,028 | 0,480 | 0,477 |
| RandomForest | 0,495 ± 0,022 | 0,486 | 0,479 |

**Résultat inattendu, à signaler honnêtement :** le K-fold aléatoire (avec scaler ajusté sur tout le jeu de données) **ne gonfle pas** les scores ici. Il n'y a pas d'écart positif mesurable. La raison probable : la direction du lendemain n'est quasiment pas prévisible, donc même avec du « futur » dans le train, il n'y a rien à exploiter. Ce protocole reste **méthodologiquement faux** (il place des jours futurs dans le train et ignore l'autocorrélation), et son danger apparaîtrait sur une cible plus persistante (niveau de prix, volatilité). Nous n'avons pas testé cette autre cible.

**Robustesse sur d'autres actifs** (split fixe, $T=30$, 3 seeds pour les réseaux, AUC test) :

| Actif | LSTM | CNN1D | LogReg | RandomForest |
|---|---|---|---|---|
| CAC 40 (`^FCHI`) | 0,518 ± 0,002 | 0,530 ± 0,008 | 0,507 | 0,533 |
| Apple | 0,501 ± 0,007 | 0,484 ± 0,011 | 0,508 | 0,504 |
| Bitcoin | 0,488 ± 0,002 | 0,506 ± 0,005 | 0,517 | 0,527 |

Quelques AUC dépassent 0,5 (CAC 40 : 0,52 à 0,53), mais sur une seule période de test, sans intervalle de confiance calculé, et pas de façon cohérente d'un actif à l'autre. Cela ne permet pas de conclure.

## 9. Discussion

- **Overfitting :** les réseaux ont des AUC de validation et de test autour de 0,5 avec un arrêt anticipé actif : ils n'apprennent pas de règle généralisable. L'écart entre validation (0,51 pour le LSTM) et test (0,48) illustre à quel point des variations de ±0,02 sont du bruit.
- **Distribution shift et régimes :** le taux de hausse passe de 54,8 % (train) à 51,4 % (test) ; la performance varie fortement d'une année à l'autre (AUC du GRU de 0,45 en 2020 à 0,56 en 2019). Le walk-forward réentraîne chaque année, ce qui limite le décalage, mais ne crée pas de signal.
- **Baselines :** un bon score ne signifie rien sans comparaison. Ici la « classe majoritaire » (Buy & Hold) est la meilleure stratégie : elle illustre le piège d'une accuracy de 51 à 55 % qui ne prouve rien.
- **Valeur économique de quelques points d'accuracy :** il faudrait un avantage supérieur aux frais et un nombre de trades élevé ; ici l'avantage est nul.

**Limites :**
1. Une seule période de test principale (2022-2024) et un actif principal ; les résultats d'autres actifs sont indicatifs.
2. Seul $T$ a été optimisé ; les autres hyperparamètres (taille des couches, dropout, learning rate) sont fixes. Un réglage plus poussé pourrait changer légèrement les résultats, mais avec des AUC aussi proches de 0,5, cela reste peu probable.
3. $T$ choisi sur la validation 2020-2021, qui recouvre deux plis du walk-forward.
4. Seuil de décision fixé à 0,5 (avec `pos_weight`) ; l'AUC n'en dépend pas.
5. Bootstrap par blocs de 10 jours ; l'autocorrélation de la volatilité n'est pas parfaitement prise en compte.
6. Pas de tests statistiques formels de comparaison entre modèles (Diebold-Mariano, DeLong) : les intervalles de confiance qui se recouvrent tous indiquent déjà l'absence de différence.
7. Sharpe calculé avec un taux sans risque nul.

## 10. Conclusion et perspectives

Avec une méthodologie rigoureuse (pas de fuite, walk-forward, baselines, frais), **ni les réseaux récurrents ni les réseaux convolutifs ne battent le hasard ou les baselines** pour prédire la direction journalière du S&P 500, et aucune stratégie ne bat le Buy & Hold. C'est un résultat négatif mais attendu, et il illustre pourquoi les protocoles du cours (split chronologique, baselines, métriques financières) sont indispensables : un protocole négligent aurait pu faire croire à un signal.

Perspectives : prédire la **volatilité** (plus persistante, donc plus prévisible) ou détecter des **anomalies/régimes** plutôt que la direction ; enrichir les données (autres actifs, données macro, sentiment) ; tester un Transformer ; ajouter un test statistique formel de comparaison.
