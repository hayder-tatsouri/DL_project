| modèle   | variante                        | AUC val       | AUC test      |
|:---------|:--------------------------------|:--------------|:--------------|
| LSTM     | toutes les features (référence) | 0.508 ± 0.011 | 0.483 ± 0.011 |
| LSTM     | sans_indicateurs_techniques     | 0.483 ± 0.011 | 0.487 ± 0.009 |
| LSTM     | winsorisation_1_99              | 0.511 ± 0.005 | 0.486 ± 0.012 |
| CNN1D    | toutes les features (référence) | 0.499 ± 0.012 | 0.462 ± 0.010 |
| CNN1D    | sans_indicateurs_techniques     | 0.503 ± 0.010 | 0.468 ± 0.013 |
| CNN1D    | winsorisation_1_99              | 0.486 ± 0.005 | 0.476 ± 0.009 |