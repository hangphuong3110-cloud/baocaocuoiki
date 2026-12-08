"""End-to-end training, evaluation, and artifact export for Corona NLP."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

from src.text_features import (
    SENTIMENT_3_ORDER,
    SENTIMENT_5_ORDER,
    SENTIMENT_5_TO_3,
    TOPIC_CATEGORIES,
    build_metadata_matrix,
    clean_nlp_text,
    clean_raw_text,
    detect_linguistic_flags,
    detect_topic_group,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = ROOT_DIR / "Corona_NLP_test.csv"
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"


def normalize_country_group(location: Any) -> str:
    """Group noisy free-text Twitter locations into major regional buckets for EDA."""
    loc = str(location or "").strip().lower()
    if not loc or loc == "nan":
        return "Unspecified"
    if any(k in loc for k in ("usa", "united states", "ny", "ca", "tx", "fl", "dc", "chicago", "los angeles", "seattle", "new york", "california", "texas")):
        return "United States"
    if any(k in loc for k in ("uk", "england", "london", "scotland", "manchester", "united kingdom", "birmingham")):
        return "United Kingdom"
    if any(k in loc for k in ("canada", "toronto", "vancouver", "montreal", "ontario")):
        return "Canada"
    if any(k in loc for k in ("india", "delhi", "mumbai", "bangalore", "hyderabad")):
        return "India"
    if any(k in loc for k in ("australia", "melbourne", "sydney", "brisbane", "victoria")):
        return "Australia"
    return "Other Countries"


def prepare_dataset(raw_path: Path = RAW_CSV_PATH) -> pd.DataFrame:
    """Load, validate, clean, and enrich Corona_NLP_test.csv."""
    df = pd.read_csv(raw_path, encoding="utf-8", encoding_errors="replace")
    df = df.dropna(subset=["OriginalTweet", "Sentiment"]).copy()
    df["OriginalTweet"] = df["OriginalTweet"].astype(str).str.strip()
    df = df[df["OriginalTweet"].str.len() > 0].reset_index(drop=True)

    df["review_id"] = df["UserName"].astype(int)
    df["screen_name"] = df["ScreenName"].astype(int)
    df["tweet_date"] = df["TweetAt"].astype(str).str.strip()
    df["tweet_date_iso"] = pd.to_datetime(df["tweet_date"], format="%d-%m-%Y").dt.strftime("%Y-%m-%d")
    df["location"] = df["Location"].fillna("Unspecified").astype(str).str.strip()
    df.loc[df["location"] == "", "location"] = "Unspecified"
    df["country_group"] = df["location"].apply(normalize_country_group)

    df["original_tweet"] = df["OriginalTweet"]
    df["text_raw"] = df["original_tweet"].apply(clean_raw_text)
    df["text_clean"] = df["original_tweet"].apply(clean_nlp_text)
    df["sentiment_5"] = df["Sentiment"].astype(str).str.strip()
    df["sentiment_3"] = df["sentiment_5"].map(SENTIMENT_5_TO_3)
    df["topic_group"] = df["original_tweet"].apply(detect_topic_group)

    flags_list = [detect_linguistic_flags(t) for t in df["original_tweet"]]
    df["word_count"] = df["original_tweet"].apply(lambda s: len(s.split()))
    df["char_count"] = df["original_tweet"].apply(len)
    df["hashtag_count"] = [int(f["hashtag_count"]) for f in flags_list]
    df["mention_count"] = df["original_tweet"].apply(lambda s: len(re.findall(r"@\w+", s)))
    df["url_count"] = df["original_tweet"].apply(lambda s: len(re.findall(r"https?://\S+", s)))
    df["exclamation_count"] = df["original_tweet"].apply(lambda s: s.count("!"))
    df["question_count"] = df["original_tweet"].apply(lambda s: s.count("?"))
    df["uppercase_ratio"] = df["original_tweet"].apply(
        lambda s: round(sum(1 for c in s if c.isupper()) / max(len(s), 1), 4)
    )
    df["has_negation"] = [bool(f["has_negation"]) for f in flags_list]
    df["has_corrupted_emoji"] = [bool(f["has_corrupted_emoji"]) for f in flags_list]
    df["has_encoding_noise"] = df["original_tweet"].str.contains(r"[\x80-\x9f]", regex=True)

    idx_train, idx_test = train_test_split(
        df.index,
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment_5"],
    )
    df["split"] = "train"
    df.loc[idx_test, "split"] = "test"
    return df


def make_models() -> dict[str, Any]:
    """Instantiate the 5 standardized classical ML algorithms."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.5, random_state=42),
        "Support Vector Machine": LinearSVC(C=0.6, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=35, random_state=42, n_jobs=-1
        ),
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "Multi-Layer Perceptron": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=0.5,
            max_iter=60,
            early_stopping=True,
            random_state=42,
        ),
    }


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute EDA statistics directly from the processed dataframe."""
    eda_stopwords = set(ENGLISH_STOP_WORDS) | {
        "http", "https", "co", "amp", "urltoken", "usertoken",
        "exclam_mark", "quest_mark", "t", "s", "m", "re", "ve", "ll",
    }

    unigram_counter: Counter[str] = Counter()
    bigram_counter: Counter[str] = Counter()
    for text in df["text_clean"]:
        tokens = [
            tok for tok in text.split()
            if len(tok) >= 2 and tok not in eda_stopwords and not tok.isdigit()
        ]
        unigram_counter.update(tokens)
        bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
        bigram_counter.update(bigrams)

    hashtag_counter: Counter[str] = Counter()
    for raw in df["original_tweet"]:
        for tag in re.findall(r"#([A-Za-z0-9_]+)", raw):
            hashtag_counter.update([tag.lower()])

    wc = df["word_count"]
    wc_clean = df["text_clean"].apply(lambda s: len(s.split()))
    daily = (
        df.groupby(["tweet_date_iso", "sentiment_3"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=SENTIMENT_3_ORDER, fill_value=0)
        .reset_index()
    )
    daily["total"] = daily[SENTIMENT_3_ORDER].sum(axis=1)

    s5_counts = df["sentiment_5"].value_counts().reindex(SENTIMENT_5_ORDER, fill_value=0)
    s3_counts = df["sentiment_3"].value_counts().reindex(SENTIMENT_3_ORDER, fill_value=0)
    topic_counts = df["topic_group"].value_counts().reindex(TOPIC_CATEGORIES, fill_value=0)
    country_counts = df["country_group"].value_counts()

    return {
        "total_samples": int(len(df)),
        "train_samples": int((df["split"] == "train").sum()),
        "test_samples": int((df["split"] == "test").sum()),
        "date_min": str(df["tweet_date_iso"].min()),
        "date_max": str(df["tweet_date_iso"].max()),
        "unique_dates": int(df["tweet_date_iso"].nunique()),
        "word_count_stats": {
            "min": int(wc.min()),
            "max": int(wc.max()),
            "mean": round(float(wc.mean()), 2),
            "median": round(float(wc.median()), 2),
            "std": round(float(wc.std()), 2),
            "q25": round(float(wc.quantile(0.25)), 2),
            "q75": round(float(wc.quantile(0.75)), 2),
        },
        "clean_word_count_stats": {
            "mean": round(float(wc_clean.mean()), 2),
            "median": round(float(wc_clean.median()), 2),
        },
        "char_count_mean": round(float(df["char_count"].mean()), 2),
        "social_signals": {
            "with_url": int((df["url_count"] > 0).sum()),
            "with_hashtag": int((df["hashtag_count"] > 0).sum()),
            "with_mention": int((df["mention_count"] > 0).sum()),
            "with_negation": int(df["has_negation"].sum()),
            "with_corrupted_emoji": int(df["has_corrupted_emoji"].sum()),
            "with_encoding_noise": int(df["has_encoding_noise"].sum()),
        },
        "sentiment_5_distribution": {k: int(v) for k, v in s5_counts.items()},
        "sentiment_3_distribution": {k: int(v) for k, v in s3_counts.items()},
        "topic_distribution": {k: int(v) for k, v in topic_counts.items()},
        "country_distribution": {str(k): int(v) for k, v in country_counts.items()},
        "top_unigrams": [{"term": k, "count": int(v)} for k, v in unigram_counter.most_common(20)],
        "top_bigrams": [{"term": k, "count": int(v)} for k, v in bigram_counter.most_common(20)],
        "top_hashtags": [{"tag": f"#{k}", "count": int(v)} for k, v in hashtag_counter.most_common(15)],
        "daily_timeline": daily.to_dict(orient="records"),
    }


def evaluate_task(
    df: pd.DataFrame,
    target_col: str,
    label_order: list[str],
    Xa_tr: Any,
    Xa_te: Any,
    Xb_tr: Any,
    Xb_te: Any,
    vec_a: TfidfVectorizer,
    vec_b: TfidfVectorizer,
    train_mask: pd.Series,
    test_mask: pd.Series,
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    """Train and evaluate all 5 models under Condition A and Condition B for a given task."""
    y_tr = df.loc[train_mask, target_col]
    y_te = df.loc[test_mask, target_col]

    results: dict[str, Any] = {
        "target_col": target_col,
        "labels": label_order,
        "feature_dims": {
            "condition_a": int(Xa_tr.shape[1]),
            "condition_b": int(Xb_tr.shape[1]),
        },
        "condition_a": {},
        "condition_b": {},
        "comparison": [],
    }
    bundle: dict[str, Any] = {
        "target_col": target_col,
        "labels": label_order,
        "vec_a": vec_a,
        "vec_b": vec_b,
        "models_a": {},
        "models_b": {},
    }
    preds_df = pd.DataFrame(index=df.index[test_mask])

    for cond_key, Xtr, Xte, store_key in [
        ("condition_a", Xa_tr, Xa_te, "models_a"),
        ("condition_b", Xb_tr, Xb_te, "models_b"),
    ]:
        models = make_models()
        for name, model in models.items():
            model.fit(Xtr, y_tr)
            y_pred = model.predict(Xte)
            bundle[store_key][name] = model

            slug = name.lower().replace(" ", "_").replace("-", "_")
            suffix = "A" if cond_key == "condition_a" else "B"
            preds_df[f"{target_col}_{slug}_{suffix}"] = y_pred

            acc = accuracy_score(y_te, y_pred) * 100.0
            macro_f1 = f1_score(y_te, y_pred, average="macro", zero_division=0) * 100.0
            weighted_f1 = f1_score(y_te, y_pred, average="weighted", zero_division=0) * 100.0
            macro_prec = precision_score(y_te, y_pred, average="macro", zero_division=0) * 100.0
            macro_rec = recall_score(y_te, y_pred, average="macro", zero_division=0) * 100.0
            cm = confusion_matrix(y_te, y_pred, labels=label_order).tolist()
            report = classification_report(
                y_te, y_pred, labels=label_order, output_dict=True, zero_division=0
            )
            per_class = {
                lbl: {
                    "precision": round(report[lbl]["precision"] * 100.0, 2),
                    "recall": round(report[lbl]["recall"] * 100.0, 2),
                    "f1": round(report[lbl]["f1-score"] * 100.0, 2),
                    "support": int(report[lbl]["support"]),
                }
                for lbl in label_order
            }

            results[cond_key][name] = {
                "accuracy": round(acc, 2),
                "macro_f1": round(macro_f1, 2),
                "weighted_f1": round(weighted_f1, 2),
                "macro_precision": round(macro_prec, 2),
                "macro_recall": round(macro_rec, 2),
                "raw_accuracy": acc,
                "raw_macro_f1": macro_f1,
                "raw_weighted_f1": weighted_f1,
                "confusion_matrix": cm,
                "per_class": per_class,
            }

    for name in results["condition_a"]:
        ma = results["condition_a"][name]
        mb = results["condition_b"][name]
        results["comparison"].append(
            {
                "model": name,
                "acc_a": ma["accuracy"],
                "acc_b": mb["accuracy"],
                "delta_acc": round(mb["raw_accuracy"] - ma["raw_accuracy"], 2),
                "macro_f1_a": ma["macro_f1"],
                "macro_f1_b": mb["macro_f1"],
                "delta_macro_f1": round(mb["raw_macro_f1"] - ma["raw_macro_f1"], 2),
                "weighted_f1_a": ma["weighted_f1"],
                "weighted_f1_b": mb["weighted_f1"],
                "delta_weighted_f1": round(mb["raw_weighted_f1"] - ma["raw_weighted_f1"], 2),
            }
        )

    # Extract top global XAI weights from Logistic Regression (Condition B)
    lr_b = bundle["models_b"]["Logistic Regression"]
    vocab_b = vec_b.get_feature_names_out()
    n_vocab = len(vocab_b)
    top_xai: dict[str, list[dict[str, float | str]]] = {}
    for idx, lbl in enumerate(lr_b.classes_):
        coefs = lr_b.coef_[idx, :n_vocab]
        top_idx = np.argsort(coefs)[-12:][::-1]
        top_xai[str(lbl)] = [
            {"feature": str(vocab_b[j]), "weight": round(float(coefs[j]), 4)}
            for j in top_idx
        ]
    results["top_xai_features"] = top_xai
    return results, bundle, preds_df


def run_pipeline() -> dict[str, Any]:
    """Run full data preparation, training, evaluation, and artifact export."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = prepare_dataset()
    processed_path = DATA_DIR / "corona_nlp_processed.csv"
    df.to_csv(processed_path, index=False, encoding="utf-8")

    train_mask = df["split"] == "train"
    test_mask = df["split"] == "test"

    # Build Condition A features (Raw unigram TF-IDF 500 dims)
    vec_a = TfidfVectorizer(max_features=500, ngram_range=(1, 1))
    Xa_tr = vec_a.fit_transform(df.loc[train_mask, "text_raw"])
    Xa_te = vec_a.transform(df.loc[test_mask, "text_raw"])

    # Build Condition B features (Clean word 1-2gram TF-IDF 3500 dims + 11 social meta dims)
    vec_b = TfidfVectorizer(
        max_features=3500, ngram_range=(1, 2), min_df=2, sublinear_tf=True
    )
    meta_tr = build_metadata_matrix(
        df.loc[train_mask, "original_tweet"], df.loc[train_mask, "text_clean"]
    )
    meta_te = build_metadata_matrix(
        df.loc[test_mask, "original_tweet"], df.loc[test_mask, "text_clean"]
    )
    Xb_tr = hstack([vec_b.fit_transform(df.loc[train_mask, "text_clean"]), csr_matrix(meta_tr)])
    Xb_te = hstack([vec_b.transform(df.loc[test_mask, "text_clean"]), csr_matrix(meta_te)])

    res3, bundle3, preds3 = evaluate_task(
        df,
        "sentiment_3",
        SENTIMENT_3_ORDER,
        Xa_tr,
        Xa_te,
        Xb_tr,
        Xb_te,
        vec_a,
        vec_b,
        train_mask,
        test_mask,
    )
    res5, bundle5, preds5 = evaluate_task(
        df,
        "sentiment_5",
        SENTIMENT_5_ORDER,
        Xa_tr,
        Xa_te,
        Xb_tr,
        Xb_te,
        vec_a,
        vec_b,
        train_mask,
        test_mask,
    )

    joblib.dump(bundle3, MODELS_DIR / "sentiment3_bundle.joblib", compress=3)
    joblib.dump(bundle5, MODELS_DIR / "sentiment5_bundle.joblib", compress=3)

    # Assemble test predictions table for Batch CSV & Error Analysis
    test_base = df.loc[
        test_mask,
        [
            "review_id",
            "tweet_date",
            "location",
            "country_group",
            "original_tweet",
            "text_clean",
            "topic_group",
            "sentiment_5",
            "sentiment_3",
            "has_negation",
            "has_corrupted_emoji",
            "word_count",
        ],
    ].copy()
    preds_all = pd.concat([test_base, preds3, preds5], axis=1)
    preds_all["lr_3_correct_A"] = (
        preds_all["sentiment_3"] == preds_all["sentiment_3_logistic_regression_A"]
    )
    preds_all["lr_3_correct_B"] = (
        preds_all["sentiment_3"] == preds_all["sentiment_3_logistic_regression_B"]
    )
    preds_all["improved_A_to_B"] = (~preds_all["lr_3_correct_A"]) & preds_all["lr_3_correct_B"]
    preds_all.to_csv(DATA_DIR / "predictions.csv", index=False, encoding="utf-8")

    eda_summary = compute_eda_summary(df)
    payload = {
        "project": {
            "title": "Ứng dụng Học máy trong Phân loại Văn bản: Thực nghiệm Phân tích Cảm xúc Corona NLP",
            "student_name": "Nguyễn Thị Phương Hằng",
            "student_id": "4651130050",
            "class_name": "Sư phạm Tin học K46",
            "advisor": "TS. Lê Quang Hùng",
            "university": "Trường Đại học Quy Nhơn - Khoa Sư phạm",
            "dataset_source": "Corona_NLP_test.csv (Coronavirus Tweets NLP, Kaggle)",
        },
        "eda": eda_summary,
        "tasks": {
            "sentiment_3": res3,
            "sentiment_5": res5,
        },
        "error_analysis": {
            "test_total": int(len(preds_all)),
            "lr_3_correct_A": int(preds_all["lr_3_correct_A"].sum()),
            "lr_3_correct_B": int(preds_all["lr_3_correct_B"].sum()),
            "improved_A_to_B_count": int(preds_all["improved_A_to_B"].sum()),
            "accuracy_on_negation_A": round(
                float(preds_all.loc[preds_all["has_negation"], "lr_3_correct_A"].mean() * 100.0), 2
            ),
            "accuracy_on_negation_B": round(
                float(preds_all.loc[preds_all["has_negation"], "lr_3_correct_B"].mean() * 100.0), 2
            ),
            "accuracy_on_corrupted_emoji_A": round(
                float(
                    preds_all.loc[preds_all["has_corrupted_emoji"], "lr_3_correct_A"].mean() * 100.0
                ),
                2,
            ),
            "accuracy_on_corrupted_emoji_B": round(
                float(
                    preds_all.loc[preds_all["has_corrupted_emoji"], "lr_3_correct_B"].mean() * 100.0
                ),
                2,
            ),
        },
    }
    with open(DATA_DIR / "experimental_results.json", "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)

    print(f"Processed dataset saved: {processed_path} ({len(df)} rows)")
    print("3-class comparison (A -> B):")
    for row in res3["comparison"]:
        print(
            f"  {row['model']:24s}: Acc {row['acc_a']:5.2f}% -> {row['acc_b']:5.2f}% ({row['delta_acc']:+.2f}%) | "
            f"Macro-F1 {row['macro_f1_a']:5.2f}% -> {row['macro_f1_b']:5.2f}% ({row['delta_macro_f1']:+.2f}%)"
        )
    print("5-class comparison (A -> B):")
    for row in res5["comparison"]:
        print(
            f"  {row['model']:24s}: Acc {row['acc_a']:5.2f}% -> {row['acc_b']:5.2f}% ({row['delta_acc']:+.2f}%) | "
            f"Macro-F1 {row['macro_f1_a']:5.2f}% -> {row['macro_f1_b']:5.2f}% ({row['delta_macro_f1']:+.2f}%)"
        )
    return payload


if __name__ == "__main__":
    run_pipeline()
