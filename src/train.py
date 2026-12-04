"""
E-commerce Review Sentiment Analysis (NLP)
------------------------------------------
Classifies customer reviews as positive or negative and surfaces the words and product
departments that drive complaints, so product and quality teams know what to fix first.

Dataset: Women's E-Commerce Clothing Reviews (23,486 real, anonymised customer reviews)
Label:   rating 4-5 -> positive, rating 1-2 -> negative (3-star reviews held out as neutral)
Run:     python src/train.py
"""
from pathlib import Path
import json
import re
import urllib.request

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "clothing_reviews.csv"
OUT = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
URL = ("https://raw.githubusercontent.com/AFAgarap/ecommerce-reviews-analysis/master/"
       "Womens%20Clothing%20E-Commerce%20Reviews.csv")


def load() -> pd.DataFrame:
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading dataset ...")
        urllib.request.urlretrieve(URL, DATA)
    df = pd.read_csv(DATA)
    df["text"] = (df["Title"].fillna("") + ". " + df["Review Text"].fillna("")).str.strip(". ")
    df = df[df["text"].str.len() > 10].copy()
    df["sentiment"] = np.select([df.Rating >= 4, df.Rating <= 2], ["positive", "negative"],
                                "neutral")
    return df


def normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def vectoriser():
    # word 1-2 grams keep negations like "not flattering" together
    return TfidfVectorizer(preprocessor=normalise, ngram_range=(1, 2), min_df=3,
                           max_df=0.9, sublinear_tf=True)


def main():
    OUT.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    df = load()
    print(df["sentiment"].value_counts().to_string())
    data = df[df.sentiment != "neutral"]
    X, y = data["text"], (data["sentiment"] == "positive").astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "Naive Bayes": ComplementNB(alpha=0.5),
        "Linear SVM": LinearSVC(C=0.5, class_weight="balanced"),
        "Logistic Regression": LogisticRegression(C=4, max_iter=3000, class_weight="balanced"),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    cv_scores = {}
    for name, m in models.items():
        pipe = Pipeline([("tfidf", vectoriser()), ("clf", m)])
        s = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1_macro", n_jobs=-1)
        cv_scores[name] = float(s.mean())
        print(f"{name:20s} CV macro-F1 = {s.mean():.3f} ± {s.std():.3f}")

    # Logistic regression is kept for deployment: near-best accuracy plus calibrated
    # probabilities and readable coefficients for the business insight step.
    best_name = max(cv_scores, key=cv_scores.get)
    final = Pipeline([("tfidf", vectoriser()), ("clf", models["Logistic Regression"])])
    final.fit(X_tr, y_tr)
    proba = final.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    macro_f1 = f1_score(y_te, pred, average="macro")
    auc = roc_auc_score(y_te, proba)
    print(f"\nLogistic Regression on test: macro-F1 {macro_f1:.3f} | ROC-AUC {auc:.3f}")
    print(classification_report(y_te, pred, target_names=["negative", "positive"]))

    # --- Business insights ---------------------------------------------------------------
    vocab = final.named_steps["tfidf"].get_feature_names_out()
    coef = final.named_steps["clf"].coef_[0]
    order = np.argsort(coef)
    neg_terms = [vocab[i] for i in order[:15]]
    pos_terms = [vocab[i] for i in order[-15:][::-1]]

    # Score every review (including 3-star ones) and rank departments by complaint rate
    df["p_positive"] = final.predict_proba(df["text"])[:, 1]
    dept = (df.dropna(subset=["Department Name"])
              .groupby("Department Name")
              .agg(reviews=("text", "size"), negative_rate=("p_positive", lambda p: (p < 0.5).mean()))
              .sort_values("negative_rate", ascending=False))

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].barh(neg_terms[::-1], -np.sort(coef)[:15][::-1], color="#dc2626")
    ax[0].set_title("Words that signal a negative review")
    ax[1].barh(pos_terms[::-1], np.sort(coef)[-15:], color="#16a34a")
    ax[1].set_title("Words that signal a positive review")
    fig.tight_layout()
    fig.savefig(OUT / "sentiment_drivers.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7, 4))
    (dept["negative_rate"] * 100).plot.bar(ax=ax, color="#f59e0b")
    ax.set_ylabel("% reviews predicted negative")
    ax.set_title("Complaint rate by department")
    plt.xticks(rotation=0)
    fig.tight_layout()
    fig.savefig(OUT / "department_complaints.png", dpi=130)

    metrics = {
        "cv_macro_f1": cv_scores,
        "best_cv_model": best_name,
        "deployed_model": "Logistic Regression (TF-IDF 1-2 grams)",
        "test_macro_f1": round(macro_f1, 4),
        "test_roc_auc": round(auc, 4),
        "train_size": int(len(X_tr)), "test_size": int(len(X_te)),
        "top_negative_terms": neg_terms[:10],
        "top_positive_terms": pos_terms[:10],
        "department_negative_rate": dept["negative_rate"].round(3).to_dict(),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(final, MODEL_DIR / "sentiment_model.joblib")
    print("Top negative terms:", ", ".join(neg_terms[:10]))
    print(dept)


if __name__ == "__main__":
    main()
