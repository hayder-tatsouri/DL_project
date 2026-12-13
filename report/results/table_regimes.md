| modèle          | régime                   |    n |   AUC |   balanced_acc |
|:----------------|:-------------------------|-----:|------:|---------------:|
| LSTM            | calme (vol20 <= médiane) |  996 | 0.508 |          0.502 |
| LSTM            | forte volatilité         | 1016 | 0.502 |          0.501 |
| GRU             | calme (vol20 <= médiane) |  996 | 0.505 |          0.508 |
| GRU             | forte volatilité         | 1016 | 0.489 |          0.482 |
| CNN1D           | calme (vol20 <= médiane) |  996 | 0.512 |          0.516 |
| CNN1D           | forte volatilité         | 1016 | 0.482 |          0.473 |
| CNNLSTM         | calme (vol20 <= médiane) |  996 | 0.502 |          0.49  |
| CNNLSTM         | forte volatilité         | 1016 | 0.486 |          0.482 |
| Majority        | calme (vol20 <= médiane) |  996 | 0.505 |          0.5   |
| Majority        | forte volatilité         | 1016 | 0.438 |          0.5   |
| SignPersistence | calme (vol20 <= médiane) |  996 | 0.488 |          0.488 |
| SignPersistence | forte volatilité         | 1016 | 0.474 |          0.474 |
| LogReg          | calme (vol20 <= médiane) |  996 | 0.494 |          0.503 |
| LogReg          | forte volatilité         | 1016 | 0.476 |          0.483 |
| RandomForest    | calme (vol20 <= médiane) |  996 | 0.487 |          0.479 |
| RandomForest    | forte volatilité         | 1016 | 0.494 |          0.494 |