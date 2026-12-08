"""Shared NLP preprocessing, feature extraction, XAI explanation, and JSON validation."""

from __future__ import annotations

import html
import json
import re
from typing import Any

import numpy as np

SENTIMENT_5_ORDER = [
    "Extremely Negative",
    "Negative",
    "Neutral",
    "Positive",
    "Extremely Positive",
]

SENTIMENT_3_ORDER = ["NEGATIVE", "NEUTRAL", "POSITIVE"]

SENTIMENT_5_TO_3 = {
    "Extremely Negative": "NEGATIVE",
    "Negative": "NEGATIVE",
    "Neutral": "NEUTRAL",
    "Positive": "POSITIVE",
    "Extremely Positive": "POSITIVE",
}

TOPIC_CATEGORIES = [
    "PANIC_SUPPLY",
    "PRICE_ECONOMY",
    "HEALTH_SAFETY",
    "DAILY_ONLINE",
    "GENERAL_NEWS",
]

POS_WORDS = {
    "good", "great", "best", "love", "safe", "thanks", "thank", "happy",
    "support", "protect", "clean", "helpful", "free", "nice", "better",
    "well", "hope", "healthy", "care", "relief", "awesome", "amazing",
    "positive", "smile", "kind", "bless", "encourage", "together", "calm",
}

NEG_WORDS = {
    "panic", "fear", "scared", "dead", "death", "died", "crisis", "shortage",
    "empty", "fake", "worst", "bad", "sick", "kill", "danger", "horrible",
    "crazy", "hoarding", "gouging", "scam", "afraid", "stupid", "awful",
    "terrible", "fail", "loss", "disaster", "angry", "sad", "worried",
    "fuck", "hell", "insane", "selfish", "greedy", "panicbuying",
}

NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "nothing", "nowhere", "without",
}

TOPIC_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "PANIC_SUPPLY",
        (
            "toilet paper", "toiletpaper", "dunnypaper", "sanitizer", "hand sanitizer",
            "shelves", "empty", "panic buying", "panicbuying", "panicshopping",
            "stock up", "stocking up", "hoarding", "sold out", "shortage", "milk powder",
            "canned", "tinned", "supply", "supplies", "supermarket", "grocery", "groceries",
        ),
    ),
    (
        "PRICE_ECONOMY",
        (
            "price", "prices", "cost", "expensive", "cheap", "gouging", "economy",
            "market", "stock", "oil", "gas", "gallon", "money", "pay", "paid",
            "afford", "profit", "dollar", "inflation", "recession", "sale",
        ),
    ),
    (
        "HEALTH_SAFETY",
        (
            "mask", "masks", "n95", "glove", "gloves", "hospital", "doctor", "nurse",
            "pharmacist", "health", "healthy", "sick", "wash", "soap", "protect",
            "immune", "vaccine", "symptom", "cdc", "who", "quarantine", "lockdown",
        ),
    ),
    (
        "DAILY_ONLINE",
        (
            "online", "amazon", "delivery", "order", "ordered", "work from home",
            "remote", "wfh", "school", "home", "store", "shop", "shopping", "food",
            "restaurant", "travel", "flight",
        ),
    ),
]

META_FEATURE_NAMES = [
    "meta_word_len_norm",
    "meta_exclam_norm",
    "meta_question_norm",
    "meta_hashtag_norm",
    "meta_has_url",
    "meta_uppercase_ratio",
    "meta_pos_lex_norm",
    "meta_neg_lex_norm",
    "meta_negation_norm",
    "meta_pos_margin",
    "meta_neg_margin",
]

META_SCALE_WEIGHT = 0.35


C1_CP1252_MAP = str.maketrans(
    {
        "\x85": " ... ",
        "\x91": "'",
        "\x92": "'",
        "\x93": '"',
        "\x94": '"',
        "\x95": " ",
        "\x96": "-",
        "\x97": "-",
    }
)


def clean_raw_text(text: Any) -> str:
    """Minimal baseline normalization preserving raw URLs, mentions, and symbols."""
    return str(text or "").lower().strip()


def _split_hashtag(match: re.Match[str]) -> str:
    tag = match.group(1)
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", tag)
    return " " + spaced.replace("_", " ") + " "


def clean_nlp_text(text: Any) -> str:
    """Normalize social-media text: repair CP1252 control chars, negations, and hashtags."""
    cleaned = html.unescape(str(text or "").translate(C1_CP1252_MAP))
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"@\w+", " ", cleaned)
    cleaned = re.sub(r"#([A-Za-z0-9_]+)", _split_hashtag, cleaned)
    cleaned = cleaned.lower()
    cleaned = re.sub(r"\bcan['’]?t\b", " can not ", cleaned)
    cleaned = re.sub(r"\bwon['’]?t\b", " will not ", cleaned)
    cleaned = re.sub(r"\bdon['’]?t\b", " do not ", cleaned)
    cleaned = re.sub(r"\bdoesn['’]?t\b", " does not ", cleaned)
    cleaned = re.sub(r"\bdidn['’]?t\b", " did not ", cleaned)
    cleaned = re.sub(r"n['’]t\b", " not", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s\!\?]", " ", cleaned)
    cleaned = re.sub(r"!+", " exclam_mark ", cleaned)
    cleaned = re.sub(r"\?+", " quest_mark ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_social_metadata(raw_text: Any, clean_text: str | None = None) -> list[float]:
    """Extract 11 non-negative structural and lexicon features from a tweet."""
    raw = str(raw_text or "")
    norm = clean_text if clean_text is not None else clean_nlp_text(raw)
    words = norm.split()
    pos_cnt = sum(1 for w in words if w in POS_WORDS)
    neg_cnt = sum(1 for w in words if w in NEG_WORDS)
    negation_cnt = sum(1 for w in words if w in NEGATION_WORDS)
    return [
        len(raw.split()) / 65.0,
        min(raw.count("!"), 5) / 5.0,
        min(raw.count("?"), 5) / 5.0,
        min(len(re.findall(r"#\w+", raw)), 10) / 10.0,
        1.0 if ("http://" in raw or "https://" in raw) else 0.0,
        sum(1 for ch in raw if ch.isupper()) / max(len(raw), 1),
        min(pos_cnt, 5) / 5.0,
        min(neg_cnt, 5) / 5.0,
        min(negation_cnt, 4) / 4.0,
        max(pos_cnt - neg_cnt, 0) / 5.0,
        max(neg_cnt - pos_cnt, 0) / 5.0,
    ]


def build_metadata_matrix(raw_texts: Any, clean_texts: Any) -> np.ndarray:
    """Build scaled non-negative metadata matrix of shape (n_samples, 11)."""
    rows = [extract_social_metadata(r, c) for r, c in zip(raw_texts, clean_texts)]
    return np.asarray(rows, dtype=np.float64) * META_SCALE_WEIGHT


def detect_topic_group(raw_text: Any) -> str:
    """Assign an exploratory COVID-19 domain topic using deterministic keywords."""
    lowered = html.unescape(str(raw_text or "")).lower()
    for topic, keywords in TOPIC_RULES:
        if any(kw in lowered for kw in keywords):
            return topic
    return "GENERAL_NEWS"


def detect_linguistic_flags(raw_text: Any) -> dict[str, Any]:
    """Detect negation cues, corrupted emoji '?' runs, hashtags, URLs, and uncertainty."""
    raw = str(raw_text or "")
    cleaned = clean_nlp_text(raw)
    tokens = set(cleaned.split())
    has_negation = bool(tokens & NEGATION_WORDS)
    has_corrupted_emoji = "??" in raw
    has_url = bool(re.search(r"https?://\S+", raw))
    hashtags = re.findall(r"#([A-Za-z0-9_]+)", raw)
    has_price_symbol = "$" in raw or "€" in raw or "£" in raw
    is_short = len(raw.split()) < 10
    return {
        "has_negation": has_negation,
        "has_corrupted_emoji": has_corrupted_emoji,
        "has_url": has_url,
        "hashtag_count": len(hashtags),
        "hashtags": hashtags[:6],
        "has_price_symbol": has_price_symbol,
        "is_short": is_short,
    }


def extract_explanation_tokens(
    clean_text: str,
    vectorizer: Any,
    classifier: Any,
    target_class: str,
    top_k: int = 6,
) -> list[dict[str, float | str]]:
    """Compute per-token linear contribution (XAI) for the predicted class."""
    if not hasattr(classifier, "coef_") or not hasattr(classifier, "classes_"):
        return []
    classes = list(classifier.classes_)
    if target_class not in classes:
        return []
    class_idx = classes.index(target_class)
    tfidf_vec = vectorizer.transform([clean_text])
    vocab = vectorizer.get_feature_names_out()
    n_vocab = len(vocab)
    coef_row = classifier.coef_[class_idx, :n_vocab]
    row_coo = tfidf_vec.tocoo()
    contribs: list[dict[str, float | str]] = []
    for col, val in zip(row_coo.col, row_coo.data):
        score = float(val * coef_row[col])
        contribs.append({"token": str(vocab[col]), "contribution": round(score, 4)})
    contribs.sort(key=lambda item: abs(float(item["contribution"])), reverse=True)
    return contribs[:top_k]


def build_prompt_json_output(
    raw_text: str,
    sentiment_3: str,
    sentiment_5: str,
    confidence: float,
    xai_tokens: list[dict[str, float | str]],
) -> dict[str, Any]:
    """Build structured JSON output aligned with Maiti et al. (2025) schema & validation."""
    flags = detect_linguistic_flags(raw_text)
    topic = detect_topic_group(raw_text)
    evidence_terms = [str(item["token"]) for item in xai_tokens[:4] if float(item["contribution"]) > 0]
    if not evidence_terms:
        evidence_terms = [str(item["token"]) for item in xai_tokens[:3]]
    uncertainty = bool(confidence < 0.48 or flags["has_corrupted_emoji"] or flags["is_short"])
    evidence_str = (
        "Key signals: " + ", ".join(evidence_terms)
        if evidence_terms
        else "Limited lexical evidence in short or noisy text"
    )
    return {
        "sentiment_3": sentiment_3,
        "sentiment_5": sentiment_5,
        "topic": topic,
        "negation_detected": bool(flags["has_negation"]),
        "ambiguous_or_corrupted_emoji": bool(flags["has_corrupted_emoji"]),
        "evidence": evidence_str,
        "uncertainty": uncertainty,
    }


def validate_model_json(payload_text: str) -> dict[str, Any]:
    """Strictly validate JSON schema and boolean/enum types (explicit parse_ok flag)."""
    try:
        data = json.loads(payload_text)
    except (json.JSONDecodeError, TypeError) as exc:
        return {"parse_ok": False, "error": f"Invalid JSON: {exc}", "data": None}

    if not isinstance(data, dict):
        return {"parse_ok": False, "error": "Root JSON must be an object", "data": None}

    required = {
        "sentiment_3",
        "sentiment_5",
        "topic",
        "negation_detected",
        "ambiguous_or_corrupted_emoji",
        "evidence",
        "uncertainty",
    }
    missing = required - set(data.keys())
    if missing:
        return {"parse_ok": False, "error": f"Missing keys: {sorted(missing)}", "data": None}

    if data["sentiment_3"] not in set(SENTIMENT_3_ORDER):
        return {"parse_ok": False, "error": "Invalid sentiment_3 label", "data": None}
    if data["sentiment_5"] not in set(SENTIMENT_5_ORDER):
        return {"parse_ok": False, "error": "Invalid sentiment_5 label", "data": None}
    if data["topic"] not in set(TOPIC_CATEGORIES):
        return {"parse_ok": False, "error": "Invalid topic category", "data": None}
    for bool_key in ("negation_detected", "ambiguous_or_corrupted_emoji", "uncertainty"):
        if not isinstance(data[bool_key], bool):
            return {"parse_ok": False, "error": f"{bool_key} must be bool", "data": None}
    if not isinstance(data["evidence"], str) or not data["evidence"].strip():
        return {"parse_ok": False, "error": "evidence must be non-empty string", "data": None}

    return {"parse_ok": True, "error": None, "data": data}
