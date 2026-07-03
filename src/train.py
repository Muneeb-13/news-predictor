"""
M516 final project pipeline:
Predict whether an online news article will become high-popularity.

The script downloads the UCI Online News Popularity dataset, trains baseline
and tree-based models, performs threshold selection using a business cost
function, and writes reproducible outputs for the report and video demo.
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

DATASET_URL = "https://archive.ics.uci.edu/static/public/332/online+news+popularity.zip"
ZIP_PATH = DATA_DIR / "online_news_popularity.zip"
CSV_PATH = DATA_DIR / "OnlineNewsPopularity.csv"
SEED = 42


def ensure_dataset() -> Path:
    """Download and extract the UCI dataset if it is not already present."""
    if CSV_PATH.exists():
        return CSV_PATH
    print("Downloading UCI Online News Popularity dataset...")
    urlretrieve(DATASET_URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        for member in zf.namelist():
            if member.endswith("OnlineNewsPopularity.csv"):
                zf.extract(member, DATA_DIR)
                extracted = DATA_DIR / member
                extracted.replace(CSV_PATH)
                break
    if not CSV_PATH.exists():
        raise FileNotFoundError("OnlineNewsPopularity.csv was not found after extraction.")
    return CSV_PATH


def load_and_prepare() -> tuple[pd.DataFrame, pd.Series, dict]:
    df = pd.read_csv(ensure_dataset())
    df.columns = [c.strip() for c in df.columns]

    # The assignment target is framed as a business decision: which articles
    # deserve extra promotion budget. Top quartile shares is a realistic
    # high-popularity class, not an arbitrary absolute number.
    threshold = int(df["shares"].quantile(0.75))
    y = (df["shares"] >= threshold).astype(int)

    feature_df = df.drop(columns=["url", "timedelta", "shares"])
    metadata = {
        "rows": int(df.shape[0]),
        "raw_columns": int(df.shape[1]),
        "predictive_features": int(feature_df.shape[1]),
        "share_threshold_top_quartile": threshold,
        "positive_rate": float(y.mean()),
        "target_positive_label": f"shares >= {threshold}",
        "dataset_url": DATASET_URL,
        "uci_page": "https://archive.ics.uci.edu/dataset/332/online+news+popularity",
        "citation": "Fernandes, K., Vinagre, P., Cortez, P., & Sernadela, P. (2015). Online News Popularity [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NS3V.",
    }
    return feature_df, y, metadata


def build_models(feature_names: list[str]) -> dict[str, Pipeline]:
    numeric_preprocess = ColumnTransformer(
        transformers=[("num", StandardScaler(), feature_names)],
        remainder="drop",
    )
    return {
        "dummy_majority": Pipeline(
            [
                ("prep", numeric_preprocess),
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("prep", numeric_preprocess),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1500,
                        class_weight="balanced",
                        solver="liblinear",
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", "passthrough"),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=350,
                        max_depth=18,
                        min_samples_leaf=4,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("prep", "passthrough"),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=260,
                        learning_rate=0.06,
                        max_leaf_nodes=31,
                        l2_regularization=0.05,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def evaluate_predictions(y_true, y_pred, y_score) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def predict_scores(model: Pipeline, x):
    if hasattr(model.named_steps["clf"], "predict_proba"):
        return model.predict_proba(x)[:, 1]
    if hasattr(model.named_steps["clf"], "decision_function"):
        raw = model.decision_function(x)
        return 1 / (1 + np.exp(-raw))
    return model.predict(x)


def choose_threshold(y_true, y_score, false_negative_cost=4, false_positive_cost=1):
    rows = []
    for threshold in np.arange(0.10, 0.91, 0.01):
        pred = (y_score >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        cost = false_negative_cost * fn + false_positive_cost * fp
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "cost": int(cost),
                "precision": float(precision_score(y_true, pred, zero_division=0)),
                "recall": float(recall_score(y_true, pred, zero_division=0)),
                "f1": float(f1_score(y_true, pred, zero_division=0)),
            }
        )
    frame = pd.DataFrame(rows)
    return frame.sort_values(["cost", "threshold"]).iloc[0].to_dict(), frame


def draw_bar_chart(metrics: pd.DataFrame, path: Path):
    img = Image.new("RGB", (1500, 850), "white")
    draw = ImageDraw.Draw(img)
    title_font = ImageFont.truetype("arialbd.ttf", 34)
    font = ImageFont.truetype("arial.ttf", 19)
    small = ImageFont.truetype("arial.ttf", 16)
    draw.text((70, 42), "Model comparison on held-out test set", fill="#202124", font=title_font)
    origin = (120, 680)
    chart_w, chart_h = 1040, 520
    for i in range(6):
        y = origin[1] - i * chart_h / 5
        draw.line((origin[0], y, origin[0] + chart_w, y), fill="#DADCE0", width=1)
        draw.text((45, y - 10), f"{i/5:.1f}", fill="#555555", font=small)
    colors = ["#4E79A7", "#59A14F", "#F28E2B"]
    metric_cols = ["precision", "recall", "f1"]
    model_names = metrics["model"].tolist()
    group_width = 220
    for gi, row in metrics.iterrows():
        gx = origin[0] + 100 + gi * group_width
        for mi, col in enumerate(metric_cols):
            val = float(row[col])
            x0 = gx + mi * 48
            h = val * chart_h
            draw.rectangle((x0, origin[1] - h, x0 + 34, origin[1]), fill=colors[mi])
            draw.text((x0 - 6, origin[1] - h - 24), f"{val:.2f}", fill="#222222", font=small)
        label = model_names[gi].replace("_", "\n")
        draw.multiline_text((gx - 5, origin[1] + 22), label, fill="#222222", font=small, spacing=3)
    for mi, col in enumerate(metric_cols):
        y = 150 + mi * 40
        draw.rectangle((1210, y, 1240, y + 22), fill=colors[mi])
        draw.text((1250, y - 2), col.title(), fill="#222222", font=font)
    img.save(path)


def draw_confusion_matrix(cm, path: Path, title: str):
    img = Image.new("RGB", (760, 640), "white")
    draw = ImageDraw.Draw(img)
    title_font = ImageFont.truetype("arialbd.ttf", 28)
    font = ImageFont.truetype("arial.ttf", 17)
    big = ImageFont.truetype("arialbd.ttf", 46)
    draw.text((80, 38), title, fill="#202124", font=title_font)
    x0, y0, s = 250, 170, 170
    max_val = max(max(row) for row in cm)
    for i in range(2):
        for j in range(2):
            intensity = int(235 - 115 * (cm[i][j] / max_val))
            fill = (intensity, intensity + 10, 255)
            draw.rectangle((x0 + j * s, y0 + i * s, x0 + (j + 1) * s, y0 + (i + 1) * s), fill=fill, outline="#1F4D78", width=3)
            text = str(cm[i][j])
            bbox = draw.textbbox((0, 0), text, font=big)
            draw.text((x0 + j * s + 85 - (bbox[2] - bbox[0]) / 2, y0 + i * s + 58), text, fill="black", font=big)
    draw.text((x0 + 17, y0 - 35), "Pred low", fill="#222222", font=font)
    draw.text((x0 + s + 15, y0 - 35), "Pred high", fill="#222222", font=font)
    draw.text((83, y0 + 72), "True low", fill="#222222", font=font)
    draw.text((77, y0 + s + 72), "True high", fill="#222222", font=font)
    img.save(path)


def draw_feature_importance(importance: pd.DataFrame, path: Path):
    top = importance.head(12).iloc[::-1]
    img = Image.new("RGB", (1300, 850), "white")
    draw = ImageDraw.Draw(img)
    title_font = ImageFont.truetype("arialbd.ttf", 32)
    font = ImageFont.truetype("arial.ttf", 18)
    small = ImageFont.truetype("arial.ttf", 15)
    draw.text((70, 40), "Top permutation-importance features", fill="#202124", font=title_font)
    x_label, x_bar, y0 = 70, 470, 120
    max_val = max(top["importance_mean"].max(), 1e-6)
    for idx, (_, row) in enumerate(top.iterrows()):
        y = y0 + idx * 54
        feature = str(row["feature"])[:40]
        draw.text((x_label, y + 7), feature, fill="#222222", font=font)
        w = int((row["importance_mean"] / max_val) * 650)
        draw.rectangle((x_bar, y, x_bar + w, y + 30), fill="#4E79A7")
        draw.text((x_bar + w + 12, y + 5), f"{row['importance_mean']:.4f}", fill="#555555", font=small)
    img.save(path)


def main():
    x, y, metadata = load_and_prepare()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=SEED
    )
    x_train, x_valid, y_train, y_valid = train_test_split(
        x_train, y_train, test_size=0.20, stratify=y_train, random_state=SEED
    )

    models = build_models(x.columns.tolist())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    cv_rows = []
    test_rows = []
    fitted = {}
    for name, model in models.items():
        print(f"Training {name}...")
        if name != "dummy_majority":
            scores = cross_validate(model, x_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
            cv_rows.append(
                {
                    "model": name,
                    **{metric: float(scores[f"test_{metric}"].mean()) for metric in scoring},
                    **{f"{metric}_std": float(scores[f"test_{metric}"].std()) for metric in scoring},
                }
            )
        model.fit(x_train, y_train)
        fitted[name] = model
        y_score = predict_scores(model, x_test)
        y_pred = (y_score >= 0.5).astype(int)
        test_rows.append({"model": name, **evaluate_predictions(y_test, y_pred, y_score)})

    cv_df = pd.DataFrame(cv_rows).sort_values("f1", ascending=False)
    test_df = pd.DataFrame(test_rows).sort_values("f1", ascending=False)

    # Use validation data for threshold/model selection to avoid tuning on the
    # test set. This aligns the final decision rule with the business objective:
    # missing a genuinely high-potential article is more costly than sending one
    # extra article for human review.
    threshold_rows = []
    threshold_tables = []
    for name, model in fitted.items():
        if name == "dummy_majority":
            continue
        valid_scores = predict_scores(model, x_valid)
        model_threshold, model_threshold_table = choose_threshold(y_valid, valid_scores)
        model_threshold["model"] = name
        threshold_rows.append(model_threshold)
        model_threshold_table.insert(0, "model", name)
        threshold_tables.append(model_threshold_table)

    threshold_selection_df = pd.DataFrame(threshold_rows).sort_values(["cost", "f1"], ascending=[True, False])
    best_model_name = threshold_selection_df.iloc[0]["model"]
    best_model = fitted[best_model_name]
    best_threshold = threshold_selection_df.iloc[0].to_dict()
    threshold_table = pd.concat(threshold_tables, ignore_index=True)
    test_scores = predict_scores(best_model, x_test)
    threshold_pred = (test_scores >= best_threshold["threshold"]).astype(int)
    threshold_metrics = evaluate_predictions(y_test, threshold_pred, test_scores)

    importances = permutation_importance(
        best_model,
        x_test,
        y_test,
        n_repeats=8,
        random_state=SEED,
        scoring="f1",
        n_jobs=-1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": x.columns,
            "importance_mean": importances.importances_mean,
            "importance_std": importances.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    metadata.update(
        {
            "train_rows": int(len(x_train)),
            "validation_rows": int(len(x_valid)),
            "test_rows": int(len(x_test)),
            "best_model_by_cv_f1": str(cv_df.iloc[0]["model"]),
            "best_model_by_validation_business_cost": best_model_name,
            "business_cost_false_negative": 4,
            "business_cost_false_positive": 1,
            "selected_threshold": best_threshold,
            "threshold_test_metrics": threshold_metrics,
        }
    )

    cv_df.to_csv(OUT_DIR / "cv_metrics.csv", index=False)
    test_df.to_csv(OUT_DIR / "test_metrics_default_threshold.csv", index=False)
    threshold_selection_df.to_csv(OUT_DIR / "model_threshold_selection_validation.csv", index=False)
    threshold_table.to_csv(OUT_DIR / "threshold_sweep_validation.csv", index=False)
    importance_df.to_csv(OUT_DIR / "feature_importance.csv", index=False)
    pd.DataFrame(
        {
            "actual_high_popularity": y_test.values,
            "predicted_default_threshold": (test_scores >= 0.5).astype(int),
            "predicted_business_threshold": threshold_pred,
            "probability_high_popularity": test_scores,
        }
    ).to_csv(OUT_DIR / "test_predictions.csv", index=False)
    with open(OUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    joblib.dump(best_model, OUT_DIR / "best_model.joblib", compress=3)

    draw_bar_chart(test_df[test_df["model"] != "dummy_majority"].reset_index(drop=True), OUT_DIR / "model_comparison.png")
    draw_confusion_matrix(threshold_metrics["confusion_matrix"], OUT_DIR / "confusion_matrix_business_threshold.png", "Business-threshold confusion matrix")
    draw_feature_importance(importance_df, OUT_DIR / "feature_importance.png")

    print("\nBest model by validation business cost:", best_model_name)
    print("Best model by CV F1:", cv_df.iloc[0]["model"])
    print("Selected threshold:", best_threshold)
    print("Business-threshold test metrics:", threshold_metrics)
    print("Outputs written to:", OUT_DIR)


if __name__ == "__main__":
    main()
