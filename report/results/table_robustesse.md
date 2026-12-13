| actif   | modèle          | AUC test      |   Sharpe stratégie |   Sharpe Buy&Hold |
|:--------|:----------------|:--------------|-------------------:|------------------:|
| ^FCHI   | LSTM            | 0.518 ± 0.002 |               0.16 |              0.15 |
| ^FCHI   | CNN1D           | 0.530 ± 0.008 |               0.55 |              0.15 |
| ^FCHI   | Majority        | 0.500         |               0.14 |              0.15 |
| ^FCHI   | SignPersistence | 0.490         |              -1.28 |              0.15 |
| ^FCHI   | LogReg          | 0.507         |              -0.16 |              0.15 |
| ^FCHI   | RandomForest    | 0.533         |              -0.19 |              0.15 |
| AAPL    | LSTM            | 0.501 ± 0.007 |              -0.17 |              0.58 |
| AAPL    | CNN1D           | 0.484 ± 0.011 |               0.64 |              0.58 |
| AAPL    | Majority        | 0.500         |               0.58 |              0.58 |
| AAPL    | SignPersistence | 0.512         |              -0.3  |              0.58 |
| AAPL    | LogReg          | 0.508         |              -0.1  |              0.58 |
| AAPL    | RandomForest    | 0.504         |               0.26 |              0.58 |
| BTC-USD | LSTM            | 0.488 ± 0.002 |               0.34 |              0.7  |
| BTC-USD | CNN1D           | 0.506 ± 0.005 |               0.73 |              0.7  |
| BTC-USD | Majority        | 0.500         |               0.7  |              0.7  |
| BTC-USD | SignPersistence | 0.477         |               0.2  |              0.7  |
| BTC-USD | LogReg          | 0.517         |               0.68 |              0.7  |
| BTC-USD | RandomForest    | 0.527         |               0.24 |              0.7  |