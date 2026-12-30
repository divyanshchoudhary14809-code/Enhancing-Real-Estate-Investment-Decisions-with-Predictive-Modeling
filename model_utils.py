from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
TRAIN_CSV = ROOT / "Housing-project-train-data.csv"
TEST_CSV = ROOT / "Housing-project-test-data.csv"


def load_data():
    for path in (TRAIN_CSV, TEST_CSV):
        if not path.exists():
            raise FileNotFoundError(f"Required data file not found: {path.name}")
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    if "SalePrice" not in train or "SalePrice" in test:
        if "SalePrice" in test:
            test = test.drop(columns="SalePrice")
        if "SalePrice" not in train:
            raise ValueError("Training data must include SalePrice.")
    return train, test


def prepare_categories(df):
    df = df.copy()
    missing_means_absent = [
        "Alley", "MasVnrType", "BsmtQual", "BsmtCond", "BsmtExposure",
        "BsmtFinType1", "BsmtFinType2", "FireplaceQu", "GarageType",
        "GarageFinish", "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature",
    ]
    for col in missing_means_absent:
        if col in df:
            df[col] = df[col].fillna("None")
    return df


def add_features(df):
    df = df.copy()
    df["TotalSF"] = df["TotalBsmtSF"].fillna(0) + df["1stFlrSF"].fillna(0) + df["2ndFlrSF"].fillna(0)
    df["TotalBath"] = (
        df["FullBath"].fillna(0) + 0.5 * df["HalfBath"].fillna(0)
        + df["BsmtFullBath"].fillna(0) + 0.5 * df["BsmtHalfBath"].fillna(0)
    )
    df["TotalPorchSF"] = (
        df["OpenPorchSF"].fillna(0) + df["EnclosedPorch"].fillna(0)
        + df["3SsnPorch"].fillna(0) + df["ScreenPorch"].fillna(0) + df["WoodDeckSF"].fillna(0)
    )
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    # TotRmsAbvGrd already includes bedrooms; adding BedroomAbvGr would double-count them.
    df["TotalRooms"] = df["TotRmsAbvGrd"]
    df["GarageSpace"] = df["GarageCars"].fillna(0) * df["GarageArea"].fillna(0)
    df["HasGarage"] = (df["GarageArea"].fillna(0) > 0).astype(int)
    df["HasBasement"] = (df["TotalBsmtSF"].fillna(0) > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"].fillna(0) > 0).astype(int)
    df["HasPool"] = (df["PoolArea"].fillna(0) > 0).astype(int)
    return df


def make_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, categorical)])


def train_project():
    raw_train, raw_test = load_data()
    train = add_features(prepare_categories(raw_train))
    test = add_features(prepare_categories(raw_test))
    y = train["SalePrice"].astype(float)
    feature_cols = [c for c in train.columns if c not in ("SalePrice", "Id")]
    X = train[feature_cols]
    X_test = test.reindex(columns=feature_cols)
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    comparison_rows = []
    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", make_preprocessor(X_tr)), ("model", estimator)])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_val)
        mse = mean_squared_error(y_val, pred)
        comparison_rows.append({"Model": name, "MSE": mse, "RMSE": np.sqrt(mse), "R2 Score": r2_score(y_val, pred)})
    comparison = pd.DataFrame(comparison_rows).sort_values("R2 Score", ascending=False).reset_index(drop=True)

    settings = [(n, lr, depth) for n in (100, 150) for lr in (0.05, 0.10) for depth in (2, 3)]
    tuning_rows, best_score, best_params, best_val_pred = [], -np.inf, None, None
    for n, lr, depth in settings:
        pipe = Pipeline([
            ("prep", make_preprocessor(X_tr)),
            ("model", GradientBoostingRegressor(n_estimators=n, learning_rate=lr, max_depth=depth, random_state=42)),
        ])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_val)
        mse, score = mean_squared_error(y_val, pred), r2_score(y_val, pred)
        tuning_rows.append({"n_estimators": n, "learning_rate": lr, "max_depth": depth,
                            "MSE": mse, "RMSE": np.sqrt(mse), "R2 Score": score})
        if score > best_score:
            best_score, best_params, best_val_pred = score, {"n_estimators": n, "learning_rate": lr, "max_depth": depth}, pred
    tuning = pd.DataFrame(tuning_rows).sort_values("R2 Score", ascending=False).reset_index(drop=True)

    final_model = Pipeline([
        ("prep", make_preprocessor(X)),
        ("model", GradientBoostingRegressor(**best_params, random_state=42)),
    ])
    final_model.fit(X, y)
    test_pred = final_model.predict(X_test)
    prep = final_model.named_steps["prep"]
    importance = pd.DataFrame({
        "Feature": prep.get_feature_names_out(),
        "Importance": final_model.named_steps["model"].feature_importances_,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    validation = pd.DataFrame({"Actual SalePrice": y_val.to_numpy(), "Predicted SalePrice": best_val_pred})
    validation["Residual"] = validation["Actual SalePrice"] - validation["Predicted SalePrice"]
    predictions = pd.DataFrame({"Id": raw_test["Id"], "Predicted SalePrice": test_pred})
    return {
        "raw_train": raw_train, "raw_test": raw_test, "train": train, "X": X,
        "model": final_model, "comparison": comparison, "tuning": tuning,
        "importance": importance, "validation": validation, "predictions": predictions,
        "metrics": {
            "mse": mean_squared_error(y_val, best_val_pred),
            "rmse": np.sqrt(mean_squared_error(y_val, best_val_pred)),
            "r2": r2_score(y_val, best_val_pred), "n_train": len(raw_train),
            "n_validation": len(y_val), "n_test": len(raw_test), "params": best_params,
        },
    }


def typical_property_row(raw_train, feature_columns):
    source = add_features(prepare_categories(raw_train.drop(columns=["SalePrice", "Id"])))
    values = {}
    for col in feature_columns:
        if pd.api.types.is_numeric_dtype(source[col]):
            values[col] = source[col].median()
        else:
            modes = source[col].mode(dropna=True)
            values[col] = modes.iloc[0] if not modes.empty else "None"
    return pd.DataFrame([values])
