"""Inference and XAI helper functions for single and batch text classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from src.text_features import (
    SENTIMENT_3_ORDER,
    SENTIMENT_5_ORDER,
    build_metadata_matrix,
    build_prompt_json_output,
    clean_nlp_text,
    clean_raw_text,
    detect_linguistic_flags,
    detect_topic_group,
    extract_explanation_tokens,
    validate_model_json,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _predict_with_probs(model: Any, X: Any, label_order: list[str]) -> tuple[str, dict[str, float]]:
    pred = str(model.predict(X)[0])
    classes = [str(c) for c in model.classes_]
    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba(X)[0]
    else:
        raw_probs = _softmax(np.asarray(model.decision_function(X)[0], dtype=np.float64))
    prob_map = {cls: round(float(prob), 4) for cls, prob in zip(classes, raw_probs)}
    ordered_probs = {lbl: prob_map.get(lbl, 0.0) for lbl in label_order}
    return pred, ordered_probs


def load_model_bundles() -> dict[str, dict[str, Any]]:
    """Load trained 3-class and 5-class joblib bundles."""
    return {
        "sentiment_3": joblib.load(MODELS_DIR / "sentiment3_bundle.joblib"),
        "sentiment_5": joblib.load(MODELS_DIR / "sentiment5_bundle.joblib"),
    }


def load_experimental_results() -> dict[str, Any]:
    """Load experimental JSON metrics and EDA summaries."""
    with open(DATA_DIR / "experimental_results.json", encoding="utf-8") as fp:
        return json.load(fp)


def predict_single_ab(
    text: str,
    model_name: str,
    bundle_3: dict[str, Any],
    bundle_5: dict[str, Any],
    task_key: str = "sentiment_3",
) -> dict[str, Any]:
    """Run parallel Condition A vs Condition B inference with XAI and JSON output."""
    raw_norm = clean_raw_text(text)
    clean_norm = clean_nlp_text(text)
    meta_mat = build_metadata_matrix([text], [clean_norm])

    active_bundle = bundle_3 if task_key == "sentiment_3" else bundle_5
    label_order = SENTIMENT_3_ORDER if task_key == "sentiment_3" else SENTIMENT_5_ORDER

    Xa = active_bundle["vec_a"].transform([raw_norm])
    Xb = hstack([active_bundle["vec_b"].transform([clean_norm]), csr_matrix(meta_mat)])

    model_a = active_bundle["models_a"][model_name]
    model_b = active_bundle["models_b"][model_name]

    pred_a, probs_a = _predict_with_probs(model_a, Xa, label_order)
    pred_b, probs_b = _predict_with_probs(model_b, Xb, label_order)

    # Also obtain paired 3-class / 5-class predictions for complete structured JSON output
    if task_key == "sentiment_3":
        s3_b = pred_b
        Xb_5 = hstack([bundle_5["vec_b"].transform([clean_norm]), csr_matrix(meta_mat)])
        s5_b, _ = _predict_with_probs(bundle_5["models_b"][model_name], Xb_5, SENTIMENT_5_ORDER)
    else:
        s5_b = pred_b
        Xb_3 = hstack([bundle_3["vec_b"].transform([clean_norm]), csr_matrix(meta_mat)])
        s3_b, _ = _predict_with_probs(bundle_3["models_b"][model_name], Xb_3, SENTIMENT_3_ORDER)

    # XAI token explanation: prefer active linear model, or fallback to Logistic Regression Condition B
    xai_clf = model_b if hasattr(model_b, "coef_") else active_bundle["models_b"]["Logistic Regression"]
    xai_tokens = extract_explanation_tokens(
        clean_norm,
        active_bundle["vec_b"],
        xai_clf,
        pred_b if hasattr(model_b, "coef_") else str(xai_clf.predict(Xb)[0]),
        top_k=8,
    )

    conf_b = float(probs_b.get(pred_b, 0.0))
    json_obj = build_prompt_json_output(text, s3_b, s5_b, conf_b, xai_tokens)
    json_str = json.dumps(json_obj, ensure_ascii=False, indent=2)
    validation = validate_model_json(json_str)

    return {
        "raw_text": text,
        "clean_text": clean_norm,
        "topic_group": detect_topic_group(text),
        "flags": detect_linguistic_flags(text),
        "condition_a": {
            "label": pred_a,
            "probabilities": probs_a,
            "confidence": float(probs_a.get(pred_a, 0.0)),
        },
        "condition_b": {
            "label": pred_b,
            "probabilities": probs_b,
            "confidence": conf_b,
            "xai_tokens": xai_tokens,
            "xai_source": model_name if hasattr(model_b, "coef_") else f"{model_name} (XAI từ Logistic Regression)",
        },
        "structured_json": json_obj,
        "structured_json_str": json_str,
        "validation": validation,
    }


def predict_batch_ab(
    df_in: pd.DataFrame,
    text_col: str,
    model_name: str,
    bundle: dict[str, Any],
) -> pd.DataFrame:
    """Run vectorized Condition A vs Condition B inference on an uploaded DataFrame."""
    texts = df_in[text_col].fillna("").astype(str).tolist()
    raw_norms = [clean_raw_text(t) for t in texts]
    clean_norms = [clean_nlp_text(t) for t in texts]
    meta_mat = build_metadata_matrix(texts, clean_norms)

    Xa = bundle["vec_a"].transform(raw_norms)
    Xb = hstack([bundle["vec_b"].transform(clean_norms), csr_matrix(meta_mat)])

    preds_a = bundle["models_a"][model_name].predict(Xa)
    preds_b = bundle["models_b"][model_name].predict(Xb)

    out = df_in.copy()
    out["clean_text"] = clean_norms
    out["topic_group"] = [detect_topic_group(t) for t in texts]
    out["has_negation"] = [detect_linguistic_flags(t)["has_negation"] for t in texts]
    out["pred_condition_A"] = preds_a
    out["pred_condition_B"] = preds_b
    out["changed_A_to_B"] = out["pred_condition_A"] != out["pred_condition_B"]
    return out
