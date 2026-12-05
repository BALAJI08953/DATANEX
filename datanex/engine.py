from __future__ import annotations

import io
import math
import os
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)
from sklearn.model_selection import (KFold, StratifiedKFold, cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


MAX_FILE_BYTES = int(os.environ.get("DATANEX_MAX_FILE_MB", "50")) * 1024 * 1024
MAX_ROWS = int(os.environ.get("DATANEX_MAX_ROWS", "500000"))


def read_dataset(name: str, content: bytes) -> pd.DataFrame:
    if not content:
        raise ValueError("The selected file is empty.")
    if len(content) > MAX_FILE_BYTES:
        raise ValueError("Files must be 50 MB or smaller in this local setup.")
    suffix = name.lower().rsplit(".", 1)[-1]
    try:
        if suffix == "csv":
            frame = pd.read_csv(io.BytesIO(content), low_memory=False)
            if len(frame) > MAX_ROWS:
                raise ValueError(f"This file contains more than the configured {MAX_ROWS:,}-row limit.")
            return frame
        if suffix in {"xlsx", "xls"}:
            frame = pd.read_excel(io.BytesIO(content))
            if len(frame) > MAX_ROWS:
                raise ValueError(f"This file contains more than the configured {MAX_ROWS:,}-row limit.")
            return frame
    except Exception as exc:
        raise ValueError(f"Could not read this file: {exc}") from exc
    raise ValueError("Upload a CSV or Excel workbook (.xlsx/.xls).")


def profile(df: pd.DataFrame) -> dict:
    rows, cols = df.shape
    total = max(rows * cols, 1)
    missing = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum()) if rows else 0
    return {
        "rows": rows,
        "columns": cols,
        "missing": missing,
        "duplicate_rows": duplicate_rows,
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
        "completeness": round(100 * (1 - missing / total), 1),
        "uniqueness": round(100 * (1 - duplicate_rows / max(rows, 1)), 1),
    }


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    result = []
    for col in df.columns:
        s = df[col]
        nonnull = s.dropna()
        row = {"Column": str(col), "Type": str(s.dtype), "Missing": int(s.isna().sum()),
               "Missing %": round(s.isna().mean() * 100, 1), "Unique": int(s.nunique(dropna=True)),
               "Unique %": round(s.nunique(dropna=True) / max(len(s), 1) * 100, 1)}
        if pd.api.types.is_numeric_dtype(s):
            row.update({"Mean": round(float(s.mean()), 3) if len(nonnull) else None,
                        "Median": round(float(s.median()), 3) if len(nonnull) else None,
                        "Min": s.min() if len(nonnull) else None, "Max": s.max() if len(nonnull) else None})
        else:
            row["Top value"] = str(nonnull.mode().iloc[0])[:80] if len(nonnull) and not nonnull.mode().empty else "—"
        result.append(row)
    return pd.DataFrame(result)


def issues(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for col in df.columns:
        s = df[col]
        miss = int(s.isna().sum())
        if miss:
            out.append({"Issue": "Missing values", "Column": str(col), "Affected rows": miss,
                        "Severity": "High" if miss / max(len(df), 1) >= .2 else "Medium",
                        "Evidence": f"{miss} null values ({miss/max(len(df),1):.1%} of rows)",
                        "Suggested action": "Review; impute using an appropriate method or retain as missing."})
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            cleaned = s.dropna().astype(str).str.strip()
            blank = int(cleaned.eq("").sum())
            if blank:
                out.append({"Issue": "Blank strings", "Column": str(col), "Affected rows": blank,
                            "Severity": "Low", "Evidence": f"{blank} values contain only whitespace",
                            "Suggested action": "Convert blank strings to missing values if appropriate."})
        if pd.api.types.is_numeric_dtype(s) and s.notna().sum() >= 8:
            q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
            if pd.notna(iqr) and iqr > 0:
                count = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
                if count:
                    out.append({"Issue": "IQR outlier candidates", "Column": str(col), "Affected rows": count,
                                "Severity": "Review", "Evidence": f"{count} values fall beyond 1.5×IQR fences",
                                "Suggested action": "Inspect context; unusual values may be valid observations."})
    duplicates = int(df.duplicated().sum()) if len(df) else 0
    if duplicates:
        out.append({"Issue": "Duplicate rows", "Column": "All columns", "Affected rows": duplicates,
                    "Severity": "Medium", "Evidence": f"{duplicates} fully duplicated records",
                    "Suggested action": "Review and remove duplicates only if repeated records are unintended."})
    return pd.DataFrame(out, columns=["Issue", "Column", "Affected rows", "Severity", "Evidence", "Suggested action"])


def quality(df: pd.DataFrame) -> dict:
    p = profile(df)
    n = max(len(df), 1)
    comp = p["completeness"]
    unique = p["uniqueness"]
    # Simple disclosed heuristic: completeness 35%, uniqueness 20%; validity and consistency
    # start at 100 and are reduced for measurable format/category evidence below.
    validity_penalty = 0.0
    for col in df.select_dtypes(include="number"):
        s = df[col].dropna()
        if len(s) >= 8:
            q1, q3 = s.quantile([.25,.75]); iqr = q3-q1
            if iqr > 0:
                validity_penalty += int(((s < q1-1.5*iqr) | (s > q3+1.5*iqr)).sum()) / n
    validity = max(0, round(100 - min(validity_penalty * 100, 35), 1))
    consistency = 100.0
    score = round(.35*comp + .2*unique + .25*validity + .2*consistency, 1)
    return {"overall": score, "completeness": comp, "uniqueness": unique, "validity": validity, "consistency": consistency,
            "formula": "Heuristic: completeness 35%, uniqueness 20%, validity 25%, consistency 20%. Validity is reduced by IQR outlier candidates; consistency is currently a neutral baseline when no domain rules are configured."}


def clean(df: pd.DataFrame, fill_numeric: str | None, fill_category: str | None,
          drop_duplicates: bool, blank_to_null: bool) -> tuple[pd.DataFrame, dict]:
    result = df.copy(deep=True)
    actions = []
    if blank_to_null:
        cols = list(result.select_dtypes(include=["object", "string"]).columns)
        for c in cols:
            before = int(result[c].isna().sum())
            result[c] = result[c].replace(r"^\s*$", np.nan, regex=True)
            n = int(result[c].isna().sum()) - before
            if n: actions.append({"operation": "Blank strings to missing", "column": str(c), "modified_rows": n})
    if fill_numeric:
        for c in result.select_dtypes(include="number").columns:
            n = int(result[c].isna().sum())
            if n:
                value = result[c].mean() if fill_numeric == "Mean" else result[c].median()
                result[c] = result[c].fillna(value)
                actions.append({"operation": f"Fill numeric missing with {fill_numeric.lower()}", "column": str(c), "modified_rows": n})
    if fill_category:
        for c in result.select_dtypes(exclude="number").columns:
            n = int(result[c].isna().sum())
            if n:
                if fill_category == "Mode" and not result[c].mode(dropna=True).empty:
                    value = result[c].mode(dropna=True).iloc[0]
                    result[c] = result[c].fillna(value)
                elif fill_category == "Missing label":
                    result[c] = result[c].fillna("Unknown")
                else:
                    continue
                actions.append({"operation": f"Fill categorical missing with {fill_category.lower()}", "column": str(c), "modified_rows": n})
    if drop_duplicates:
        n = int(result.duplicated().sum())
        if n:
            result = result.drop_duplicates().reset_index(drop=True)
            actions.append({"operation": "Remove duplicate rows", "column": "All columns", "modified_rows": n})
    return result, {"actions": actions, "rows_before": len(df), "rows_after": len(result)}


def evaluate_model(df: pd.DataFrame, target: str, features: list[str], task: str,
                   algorithm: str, test_fraction: float = 0.2) -> dict:
    """Fit a preprocessing+estimator pipeline with a held-out score and CV summary."""
    if target not in df or not features:
        raise ValueError("Choose an available target and at least one predictor.")
    if target in features:
        raise ValueError("The target cannot also be a predictor.")
    if len(df) < 30:
        raise ValueError("At least 30 records are required for this baseline evaluation.")
    data = df[features + [target]].dropna(subset=[target]).copy()
    y = data.pop(target)
    if task == "classification":
        counts = y.value_counts()
        if y.nunique() < 2:
            raise ValueError("Classification needs at least two target classes.")
        if counts.min() < 2:
            raise ValueError("Each class needs at least two records for a stratified split.")
    elif task == "regression":
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        data, y = data.loc[valid], y.loc[valid]
        if y.nunique() < 2:
            raise ValueError("Regression needs at least two distinct numeric target values.")
    else:
        raise ValueError("Choose classification or regression.")
    if len(data) < 30:
        raise ValueError("Fewer than 30 rows remain after removing missing target values.")
    if len(data) > 100_000:
        raise ValueError("This local baseline evaluator is limited to 100,000 labeled rows. Create a smaller analysis dataset first.")

    numeric = list(data.select_dtypes(include="number").columns)
    categorical = [c for c in data.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", max_categories=100)),
        ]), categorical))
    preprocess = ColumnTransformer(transformers, remainder="drop")
    models = {
        "Logistic Regression": ("classification", LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Decision Tree": ("classification", DecisionTreeClassifier(max_depth=8, random_state=42, class_weight="balanced")),
        "Random Forest Classifier": ("classification", RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, class_weight="balanced_subsample", n_jobs=-1)),
        "Linear Regression": ("regression", LinearRegression()),
        "Random Forest Regressor": ("regression", RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)),
        "Gradient Boosting Regressor": ("regression", GradientBoostingRegressor(n_estimators=100, max_depth=2, random_state=42)),
    }
    if algorithm not in models or models[algorithm][0] != task:
        raise ValueError("The selected algorithm does not match the modeling task.")
    estimator = models[algorithm][1]
    pipeline = Pipeline([("preprocess", preprocess), ("model", estimator)])
    stratify = y if task == "classification" and y.value_counts().min() >= 2 else None
    if stratify is not None:
        classes = y.nunique()
        if math.ceil(len(y) * test_fraction) < classes or len(y) - math.ceil(len(y) * test_fraction) < classes:
            raise ValueError("The holdout split is too small for the number of classes. Add records or combine rare classes before evaluation.")
    X_train, X_test, y_train, y_test = train_test_split(data, y, test_size=test_fraction, random_state=42, stratify=stratify)
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    result = {"algorithm": algorithm, "task": task, "target": target, "features": list(features),
              "pipeline": pipeline, "train_rows": len(X_train), "test_rows": len(X_test),
              "feature_count": len(features), "holdout": {}, "cv": {}, "confusion": None, "classes": None,
              "training_ranges": {c:(float(X_train[c].min()),float(X_train[c].max())) for c in numeric if X_train[c].notna().any()}}
    if task == "classification":
        result["holdout"] = {
            "Accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "Precision (weighted)": round(float(precision_score(y_test, pred, average="weighted", zero_division=0)), 4),
            "Recall (weighted)": round(float(recall_score(y_test, pred, average="weighted", zero_division=0)), 4),
            "F1 (weighted)": round(float(f1_score(y_test, pred, average="weighted", zero_division=0)), 4),
        }
        labels = sorted(y.dropna().astype(str).unique())
        result["classes"] = labels
        result["confusion"] = confusion_matrix(y_test.astype(str), pd.Series(pred).astype(str), labels=labels).tolist()
        min_class = int(y.value_counts().min())
        folds = min(5, min_class)
        if folds >= 2 and len(X_train) >= folds:
            cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
            cv_scores = cross_val_score(pipeline, data, y, cv=cv, scoring="f1_weighted", n_jobs=1)
            result["cv"] = {"F1 weighted mean": round(float(cv_scores.mean()), 4), "F1 weighted SD": round(float(cv_scores.std()), 4), "folds": folds}
    else:
        result["holdout"] = {
            "MAE": round(float(mean_absolute_error(y_test, pred)), 4),
            "MSE": round(float(mean_squared_error(y_test, pred)), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 4),
            "R²": round(float(r2_score(y_test, pred)), 4),
        }
        folds = min(5, len(data))
        if folds >= 2:
            cv = KFold(n_splits=folds, shuffle=True, random_state=42)
            mae_scores = -cross_val_score(pipeline, data, y, cv=cv, scoring="neg_mean_absolute_error", n_jobs=1)
            result["cv"] = {"MAE mean": round(float(mae_scores.mean()), 4), "MAE SD": round(float(mae_scores.std()), 4), "folds": folds}
    return result
