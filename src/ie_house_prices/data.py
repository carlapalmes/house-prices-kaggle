"""Data loading, feature engineering, and encoding utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


# 1. Load raw data

def load_data(
    train_path: str,
    test_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load train/test CSVs and separate Id columns.

    Returns
    -------
    train_df : DataFrame without Id, **with** SalePrice
    test_df  : DataFrame without Id, **without** SalePrice
    train_ids, test_ids : Series of original Id values
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_ids = train_df.pop("Id")
    test_ids = test_df.pop("Id")

    return train_df, test_df, train_ids, test_ids


# 1b. Remove outliers

def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove identified outliers from the training set.

    Two houses have GrLivArea > 4000 sqft but sold for under $200k —
    these are likely partial sales that don't reflect true market value.
    Removing them prevents the model from learning misleading patterns.
    """
    mask = (df["GrLivArea"] > 4000) & (df["SalePrice"] < 200000)
    n_removed = mask.sum()
    df = df[~mask].reset_index(drop=True)
    print(f"Removed {n_removed} outlier(s). New shape: {df.shape}")
    return df


# 2. Feature engineering (leak-free: stats computed from train only)

def engineer_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute missing values and create derived features.

    *All fill values (medians, modes) are computed from the TRAINING set
    only, then applied to both train and test to prevent data leakage.*

    Parameters
    ----------
    train_df : training DataFrame with SalePrice column
    test_df  : test DataFrame (without SalePrice)

    Returns
    -------
    X       : engineered training features (without SalePrice)
    X_test  : engineered test features
    """
    X = train_df.drop("SalePrice", axis=1).copy()
    X_test = test_df.copy()

    # --- 2a. Missing-value imputation ----------------------------------------

    # Categoricals where NaN means "None / not present" (domain knowledge (mentioned in data description),
    # no statistics involved — safe to apply directly to both train and test)
    none_cols = [
        "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
        "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
        "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature",
        "MasVnrType",
    ]
    for col in none_cols:
        X[col] = X[col].fillna("None")
        X_test[col] = X_test[col].fillna("None")

    # Numericals where NaN means 0 (domain knowledge (mentioned in data description) — no leakage)
    zero_cols = [
        "MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF",
        "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "GarageCars",
        "GarageArea", "GarageYrBlt",
    ]
    for col in zero_cols:
        X[col] = X[col].fillna(0)
        X_test[col] = X_test[col].fillna(0)

    # LotFrontage: neighbourhood median COMPUTED FROM TRAIN ONLY
    lot_medians = X.groupby("Neighborhood")["LotFrontage"].median()
    # Global fallback in case test has a neighbourhood not in train
    global_lot_median = X["LotFrontage"].median()

    for df in [X, X_test]:
        for idx in df[df["LotFrontage"].isna()].index:
            nbhd = df.loc[idx, "Neighborhood"]
            df.loc[idx, "LotFrontage"] = lot_medians.get(nbhd, global_lot_median)

    # Remaining categoricals: mode COMPUTED FROM TRAIN ONLY
    cat_modes = {}
    for col in X.select_dtypes(include="object").columns:
        if X[col].isna().any() or X_test[col].isna().any():
            cat_modes[col] = X[col].mode()[0]

    for col, mode_val in cat_modes.items():
        X[col] = X[col].fillna(mode_val)
        X_test[col] = X_test[col].fillna(mode_val)

    # Remaining numericals: median COMPUTED FROM TRAIN ONLY
    num_medians = {}
    for col in X.select_dtypes(include=["int64", "float64"]).columns:
        if X[col].isna().any() or X_test[col].isna().any():
            num_medians[col] = X[col].median()

    for col, med_val in num_medians.items():
        X[col] = X[col].fillna(med_val)
        X_test[col] = X_test[col].fillna(med_val)

    # --- 2b. Derived features ------------------------------------------------
    # We create new columns by combining existing ones so the model gets
    # stronger and more intuitive signals

    for df in [X, X_test]:

        # Total square footage of the house (including basement and both floors)
        df["TotalSF"] = (
            df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
        )

        # Total number of bathrooms (full + half, including basement)
        df["TotalBath"] = (
            df["FullBath"]
            + 0.5 * df["HalfBath"]
            + df["BsmtFullBath"]
            + 0.5 * df["BsmtHalfBath"]
        )

        # Total porch square footage
        df["TotalPorchSF"] = (
            df["OpenPorchSF"]
            + df["EnclosedPorch"]
            + df["3SsnPorch"]
            + df["ScreenPorch"]
            + df["WoodDeckSF"]
        )

        # Age of the house
        df["HouseAge"] = df["YrSold"] - df["YearBuilt"]

        # Time since last remodel
        df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]

        # Binary flags for presence of certain features (1 if present, 0 if not)
        df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
        df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
        df["Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(int)
        df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
        df["HasPool"] = (df["PoolArea"] > 0).astype(int)

    return X, X_test



# 3. Encode categoricals (label encoding for XGBoost)

def encode_categoricals(
    X: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, LabelEncoder]]:
    """Label-encode all object columns consistently across train and test.

    The encoder is fitted on the combined categories so that both sets
    share the same integer mapping.
    
    Returns the encoded DataFrames and a dict of fitted LabelEncoders.
    """
    label_encoders: dict[str, LabelEncoder] = {}
    cat_cols = X.select_dtypes(include="object").columns

    for col in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([X[col], X_test[col]], axis=0).astype(str)
        le.fit(combined)
        X[col] = le.transform(X[col].astype(str))
        X_test[col] = le.transform(X_test[col].astype(str))
        label_encoders[col] = le

    return X, X_test, label_encoders


# 4. Scale features (required for neural networks)

def scale_features(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame | None = None,
    X_test: pd.DataFrame | None = None,
) -> tuple:
    """Scale features using StandardScaler fitted on train only to prevent data leakage.

    Neural networks require scaled inputs because they use gradient-based
    optimisation so features with larger magnitudes would dominate the
    gradients and slow convergence. Tree-based models do NOT need this.

    Returns
    -------
    Tuple of (X_train_scaled, [X_valid_scaled], [X_test_scaled], scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )

    outputs = [X_train_scaled]

    if X_valid is not None:
        X_valid_scaled = pd.DataFrame(
            scaler.transform(X_valid),
            columns=X_valid.columns,
            index=X_valid.index,
        )
        outputs.append(X_valid_scaled)

    if X_test is not None:
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index,
        )
        outputs.append(X_test_scaled)

    outputs.append(scaler)
    return tuple(outputs)