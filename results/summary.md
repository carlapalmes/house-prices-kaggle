# Results Summary

| Model | Val RMSLE | 5-Fold CV RMSLE |
|-------|-----------|------------------|
| Random Forest Baseline | 0.13432 | — |
| XGBoost (tuned) | 0.11273 | 0.11522 ± 0.00648 |
| PyTorch Neural Network | 0.13068 | 0.12278 ± 0.01126 |
| **Ensemble (90/10)** | **0.11234** | — |

Best XGBoost params: {'colsample_bytree': 0.6, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 1, 'reg_alpha': 0.05, 'reg_lambda': 1.0, 'subsample': 0.6}
XGBoost trees: 464
Neural network best epoch: 42
Ensemble weights: XGBoost=0.90, PyTorch=0.10

Submission model: XGBoost {'n_estimators': 427, 'learning_rate': 0.03, 'max_depth': 4, 'subsample': 0.6, 'colsample_bytree': 0.6, 'reg_alpha': 0.01, 'reg_lambda': 1.0}, neural network trained for 39 epochs
