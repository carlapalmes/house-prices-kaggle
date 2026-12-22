# House Prices: predicting sale prices in Ames, Iowa

Kaggle competition [House Prices – Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques). IE University, AI course project, September 2026.

**Author.** Carla Palmés Monzón (Kaggle: `carlapalms`)

**Objective.** Predict the sale price of 1,459 houses from 79 features that describe lot size, building quality, garage, basement, porches and more. Submissions are scored with RMSLE (root mean squared logarithmic error), so an error of 10% counts the same on a cheap house and an expensive one.

**Approach.** I built a PyTorch neural network as the main model and trained XGBoost to compare. A Random Forest with default settings is the baseline. The final submission is a weighted average of XGBoost and the neural network.

## Results

| Model | Validation RMSLE | 5-fold CV RMSLE |
|---|---|---|
| Random Forest (baseline) | 0.13432 | — |
| PyTorch neural network | 0.13068 | 0.12278 ± 0.01126 |
| XGBoost (tuned) | 0.11273 | 0.11522 ± 0.00648 |
| **Ensemble (90% XGBoost, 10% NN)** | **0.11234** | — |

XGBoost beats the neural network, which is expected with only 1,460 training rows of tabular data. Even so, giving the network 10% of the weight lowers the error a little, because it learns patterns the trees miss.

![Model comparison](results/model_comparison.png)

## What I did

**Exploratory analysis.** SalePrice is right-skewed (mean $181k, median $163k), so I trained on log(SalePrice). This makes the distribution close to normal and means the loss matches RMSLE directly. The strongest predictors are OverallQual (r = 0.79), GrLivArea (0.71), GarageCars (0.64) and TotalBsmtSF (0.61). I removed two outliers: houses over 4,000 sqft that sold for under $200k.

![Price distribution](results/price_distribution.png)

**Feature engineering without leakage.** Every statistic used for imputation is computed on the training set only and then applied to the test set. NaNs that mean "absent" (PoolQC, Alley) become "None", and NaNs that mean zero (GarageArea) become 0. LotFrontage is filled with the neighbourhood median. I added 10 features, among them TotalSF, TotalBath, HouseAge and flags for garage, basement and pool.

**Neural network.** Four layers (256 → 128 → 64 → 1) with BatchNorm, LeakyReLU and 10–15% dropout, trained with Adam, mini-batches of 64 and early stopping. Inputs are scaled to mean 0, std 1. I also standardised the target: log-price has a mean of about 12, and a network that starts with weights near zero wastes epochs learning that offset. This one change improved RMSLE from 0.29 to 0.13.

**XGBoost.** Grid search over 972 parameter combinations with 5-fold cross-validation (4,860 fits). The best setting uses strong regularisation: learning rate 0.03, max depth 3, 0.6 row and column subsampling. Early stopping keeps 464 trees.

**Ensemble.** I tested weights from 70/30 to 95/5. 90% XGBoost and 10% neural network gave the lowest validation error (tied with 85/15).

**Submission.** Both models are retrained on all training houses and blended 90/10. The submitted file used XGBoost with 427 trees, max depth 4, learning rate 0.03, 0.6 subsampling, reg_alpha 0.01 and reg_lambda 1.0, very close to the grid search best, and the neural network trained for 39 epochs. Re-running the notebook reproduces `submission.csv` (differences only in floating-point rounding, below one millionth of a dollar).

The full write-up is in [House Prices Prediction Report.pdf](House%20Prices%20Prediction%20Report.pdf) (Word version: [.docx](House%20Prices%20Prediction%20Report.docx)).

## Project structure

```
carlapalms/
├── README.md                            this file
├── House Prices Prediction Report.pdf   two-page report
├── House Prices Prediction Report.docx  the same report in Word
├── pyproject.toml                       package info and dependencies (src layout)
├── environment.yml                      conda environment "carlapalms"
├── submission.csv                       final Kaggle submission (written by the notebook)
├── data/                                train.csv and test.csv (not committed, see "How to run")
├── notebooks/
│   └── house_prices_notebook.ipynb      main notebook: EDA, models, ensemble, submission
├── src/ie_house_prices/
│   ├── data.py                          loading, outlier removal, feature engineering, encoding, scaling
│   └── validation.py                    RMSLE, cross-validation, PyTorch dataset, training and prediction
└── results/                             written by the notebook
    ├── price_distribution.png
    ├── model_comparison.png
    └── summary.md                       results table and best parameters
```

## How to run

Create the environment and install the package, from the project root:

```bash
conda env create -f environment.yml
conda activate carlapalms
pip install kagglehub
pip install -e .
```

The data is not in the repository. There are two ways to get it:

- **Manual.** Download `train.csv` and `test.csv` from the [competition data page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and put them in a `data/` folder in the project root. The notebook uses them if they are there.
- **Automatic.** If `data/` is empty, the notebook downloads the files with `kagglehub`. This needs a Kaggle API token: create one at [kaggle.com/settings](https://www.kaggle.com/settings) (API → Create New Token), save it as `~/.kaggle/kaggle.json` with `chmod 600`, and accept the competition rules on Kaggle once.

Then open the notebook and run all cells:

```bash
jupyter notebook notebooks/house_prices_notebook.ipynb
```

It trains the three models and the ensemble, saves the plots and `summary.md` to `results/`, and writes `submission.csv` to the project root.
