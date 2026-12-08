"""Generate publication-quality Vietnamese figures for the essay report."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.text_features import C1_CP1252_MAP, SENTIMENT_3_ORDER, SENTIMENT_5_ORDER

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "figures"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

COLOR_BLUE = "#1D4ED8"
COLOR_BLUE_LIGHT = "#93C5FD"
COLOR_GREEN = "#059669"
COLOR_AMBER = "#D97706"
COLOR_RED = "#DC2626"
COLOR_SLATE = "#475569"
COLOR_VIOLET = "#7C3AED"


def load_artifacts() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load processed dataset, test predictions, and experimental results."""
    df = pd.read_csv(DATA_DIR / "corona_nlp_processed.csv")
    preds = pd.read_csv(DATA_DIR / "predictions.csv")
    with open(DATA_DIR / "experimental_results.json", encoding="utf-8") as fp:
        results = json.load(fp)
    return df, preds, results


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    fc: str,
    ec: str,
    title_color: str = "#0F172A",
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.6,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.3,
        color="#334155",
    )


def _draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#475569") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", lw=1.8, color=color, mutation_scale=14),
    )


def draw_pipeline_diagram(results: dict[str, Any]) -> None:
    """Fig 01: End-to-end A/B experimental workflow diagram."""
    eda = results["eda"]
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.95,
        "QUY TRÌNH THỰC NGHIỆM PHÂN LOẠI VĂN BẢN THEO HAI ĐIỀU KIỆN A / B",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#1E3A8A",
    )

    # Top row: Data acquisition & stratified split
    _draw_box(
        ax,
        0.04,
        0.67,
        0.27,
        0.18,
        "1. Dữ liệu Corona NLP (Kaggle)",
        f"{eda['total_samples']:,} tweet tiếng Anh (02–16/03/2020)\n5 lớp cường độ & 3 lớp cực tính",
        "#EFF6FF",
        "#1D4ED8",
    )
    _draw_box(
        ax,
        0.365,
        0.67,
        0.27,
        0.18,
        "2. Làm sạch & Gắn nhãn chuẩn",
        "Khôi phục CP1252, tách hashtag, giữ phủ định\n862 mẫu nhiễu mã hóa & 310 mẫu mất emoji",
        "#F0FDF4",
        "#059669",
    )
    _draw_box(
        ax,
        0.69,
        0.67,
        0.27,
        0.18,
        "3. Phân tầng Train / Test (80/20)",
        f"Huấn luyện: {eda['train_samples']:,} mẫu | Kiểm thử: {eda['test_samples']} mẫu\nstratify=sentiment_5, random_state=42",
        "#FEF3C7",
        "#D97706",
    )
    _draw_arrow(ax, 0.31, 0.76, 0.365, 0.76)
    _draw_arrow(ax, 0.635, 0.76, 0.69, 0.76)

    # Middle row: Condition A vs Condition B
    _draw_box(
        ax,
        0.08,
        0.36,
        0.39,
        0.19,
        "Điều kiện A: Văn bản thô (Baseline)",
        "Giữ nguyên URL, @mention, ký tự nhiễu\nTF-IDF Unigram (500 chiều) -> 5 mô hình ML",
        "#F8FAFC",
        "#64748B",
    )
    _draw_box(
        ax,
        0.53,
        0.36,
        0.39,
        0.19,
        "Điều kiện B: Chuẩn hóa NLP + Đặc trưng xã hội",
        "Word TF-IDF (1–2 gram, 3.500 chiều) + 11 đặc trưng\ncấu trúc & từ điển cảm xúc (3.511 chiều) -> 5 mô hình ML",
        "#EEF2FF",
        "#4338CA",
    )
    _draw_arrow(ax, 0.75, 0.67, 0.28, 0.55)
    _draw_arrow(ax, 0.82, 0.67, 0.72, 0.55)

    # Bottom row: Evaluation & Web app
    _draw_box(
        ax,
        0.18,
        0.06,
        0.64,
        0.19,
        "4. Đánh giá định lượng, Giải thích XAI & Ứng dụng Web TextSense NLP",
        "Đối sánh 5 thuật toán (LR, SVM, RF, NB, MLP) trên bài toán 3 lớp & 5 lớp\nAccuracy, Macro-F1, Weighted-F1, Ma trận nhầm lẫn, XAI & Xuất JSON cấu trúc",
        "#ECFEFF",
        "#0E7490",
    )
    _draw_arrow(ax, 0.28, 0.36, 0.40, 0.25)
    _draw_arrow(ax, 0.72, 0.36, 0.60, 0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_01_pipeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_architecture_diagram() -> None:
    """Fig 02: Feature fusion, XAI weights, and structured JSON output architecture."""
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.95,
        "KIẾN TRÚC TRÍCH XUẤT ĐẶC TRƯNG ĐA TẦNG, GIẢI THÍCH XAI & ĐẦU RA CẤU TRÚC",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#1E3A8A",
    )

    _draw_box(
        ax,
        0.02,
        0.56,
        0.21,
        0.24,
        "Văn bản gốc Tweet (Ti)",
        "\"I don’t understand the run\non toilet paper... #covid19\"",
        "#EFF6FF",
        "#2563EB",
    )
    _draw_box(
        ax,
        0.02,
        0.20,
        0.21,
        0.24,
        "Tiền xử lý NLP chuẩn hóa",
        "Khôi phục CP1252 (don't -> do not)\nTách #Hashtag, lọc URL/@mention",
        "#F0FDF4",
        "#059669",
    )
    _draw_arrow(ax, 0.125, 0.56, 0.125, 0.44)

    _draw_box(
        ax,
        0.28,
        0.60,
        0.23,
        0.20,
        "Nhánh TF-IDF N-gram",
        "Unigram + Bigram (sublinear_tf)\n3.500 chiều trọng số từ vựng",
        "#FEF3C7",
        "#D97706",
    )
    _draw_box(
        ax,
        0.28,
        0.20,
        0.23,
        0.24,
        "Nhánh Đặc trưng Xã hội",
        "11 chiều: Độ dài, ! / ?, viết hoa,\nHashtag, URL, Từ điển +/- & Phủ định",
        "#FFF1F2",
        "#E11D48",
    )
    _draw_arrow(ax, 0.23, 0.36, 0.28, 0.68)
    _draw_arrow(ax, 0.23, 0.30, 0.28, 0.32)

    _draw_box(
        ax,
        0.56,
        0.39,
        0.16,
        0.28,
        "Hợp nhất Vector\n(3.511 chiều)",
        "5 bộ phân loại:\nLR, SVM, MLP,\nRF, Naïve Bayes",
        "#EEF2FF",
        "#4338CA",
    )
    _draw_arrow(ax, 0.51, 0.70, 0.56, 0.57)
    _draw_arrow(ax, 0.51, 0.32, 0.56, 0.48)

    json_box_text = (
        '{\n'
        '  "sentiment_3": "NEGATIVE",\n'
        '  "sentiment_5": "Negative",\n'
        '  "topic": "PANIC_SUPPLY",\n'
        '  "negation_detected": true,\n'
        '  "evidence": "do not, toilet",\n'
        '  "uncertainty": false\n'
        '}'
    )
    box = patches.FancyBboxPatch(
        (0.76, 0.18),
        0.22,
        0.66,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=1.5,
        edgecolor="#0F766E",
        facecolor="#0F172A",
    )
    ax.add_patch(box)
    ax.text(0.87, 0.78, "ĐẦU RA JSON & XAI", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#38BDF8")
    ax.text(0.774, 0.45, json_box_text, ha="left", va="center", fontsize=7.5, family="monospace", color="#E2E8F0")
    _draw_arrow(ax, 0.72, 0.53, 0.76, 0.53)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_02_feature_xai_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_eda_length(df: pd.DataFrame, results: dict[str, Any]) -> None:
    """Fig 03: Word count distribution histogram."""
    stats = results["eda"]["word_count_stats"]
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=300)
    ax.hist(df["word_count"], bins=30, color="#3B82F6", edgecolor="white", alpha=0.88)
    ax.axvline(stats["mean"], color=COLOR_RED, linestyle="--", linewidth=2, label=f"Trung bình: {stats['mean']:.2f} từ")
    ax.axvline(stats["median"], color=COLOR_GREEN, linestyle=":", linewidth=2.2, label=f"Trung vị: {stats['median']:.1f} từ")
    ax.set_title(
        f"Phân bố độ dài số từ của văn bản gốc (OriginalTweet) trên {len(df):,} mẫu Corona NLP\n"
        f"(Min = {stats['min']} từ | Max = {stats['max']} từ | Độ lệch chuẩn = {stats['std']:.2f} từ)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Số lượng từ trong mỗi tweet (word_count)", fontsize=10.5)
    ax.set_ylabel("Số lượng mẫu (tần số)", fontsize=10.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_03_eda_length.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_eda_ngrams_hashtags(results: dict[str, Any]) -> None:
    """Fig 04: Top 15 Unigrams, Bigrams, and Top 12 Hashtags."""
    eda = results["eda"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.8), dpi=300)

    panels = [
        ("Top 15 từ đơn (Unigrams)", eda["top_unigrams"][:15], "term", COLOR_BLUE),
        ("Top 15 cụm hai từ (Bigrams)", eda["top_bigrams"][:15], "term", COLOR_GREEN),
        ("Top 12 Hashtags nổi bật", eda["top_hashtags"][:12], "tag", COLOR_VIOLET),
    ]
    for ax, (title, items, key, color) in zip(axes, panels):
        labels = [it[key] for it in reversed(items)]
        counts = [it["count"] for it in reversed(items)]
        bars = ax.barh(labels, counts, color=color, alpha=0.88)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Tần suất xuất hiện", fontsize=9.5)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        max_c = max(counts) if counts else 1
        ax.set_xlim(0, max_c * 1.18)
        for bar, val in zip(bars, counts):
            ax.text(val + max_c * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=8)

    fig.suptitle(
        "Phân tích tần suất từ khóa và Hashtag đặc trưng trong tập dữ liệu Corona NLP (n = 3.798)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_04_eda_ngrams_hashtags.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_eda_labels_timeline(results: dict[str, Any]) -> None:
    """Fig 05: 5-class & 3-class sentiment distribution, topics, and daily timeline."""
    eda = results["eda"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=300)

    # Panel 1: 5-class distribution
    s5 = eda["sentiment_5_distribution"]
    s5_labels = ["Ext.\nNegative", "Negative", "Neutral", "Positive", "Ext.\nPositive"]
    s5_vals = [s5[k] for k in SENTIMENT_5_ORDER]
    s5_colors = ["#991B1B", "#DC2626", "#64748B", "#10B981", "#047857"]
    bars1 = axes[0].bar(s5_labels, s5_vals, color=s5_colors, alpha=0.9)
    axes[0].set_title("Phân bố 5 lớp cảm xúc gốc", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Số lượng tweet")
    axes[0].set_ylim(0, max(s5_vals) * 1.18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    total = sum(s5_vals)
    for b, v in zip(bars1, s5_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 22, f"{v}\n({v/total:.1%})", ha="center", fontsize=8)

    # Panel 2: 3-class & topic summary
    topics = eda["topic_distribution"]
    t_names = list(topics.keys())
    t_vals = list(topics.values())
    bars2 = axes[1].barh(t_names[::-1], t_vals[::-1], color="#2563EB", alpha=0.88)
    axes[1].set_title("Phân bố 5 nhóm chủ đề nội dung", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Số lượng tweet")
    axes[1].set_xlim(0, max(t_vals) * 1.24)
    axes[1].grid(axis="x", linestyle="--", alpha=0.3)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    for b, v in zip(bars2, t_vals[::-1]):
        axes[1].text(v + 35, b.get_y() + b.get_height() / 2, f"{v:,} ({v/total:.1%})", va="center", fontsize=8)

    # Panel 3: Daily timeline
    tl = pd.DataFrame(eda["daily_timeline"])
    dates_short = [d[5:] for d in tl["tweet_date_iso"]]
    axes[2].plot(dates_short, tl["NEGATIVE"], marker="o", color=COLOR_RED, linewidth=2, label="NEGATIVE")
    axes[2].plot(dates_short, tl["POSITIVE"], marker="s", color=COLOR_GREEN, linewidth=2, label="POSITIVE")
    axes[2].plot(dates_short, tl["NEUTRAL"], marker="^", color=COLOR_SLATE, linewidth=2, label="NEUTRAL")
    axes[2].set_title("Diễn biến cảm xúc theo ngày (03/2020)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Số lượng tweet / ngày")
    axes[2].tick_params(axis="x", rotation=45, labelsize=8)
    axes[2].grid(True, linestyle="--", alpha=0.3)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)
    axes[2].legend(fontsize=8.5, frameon=True)

    fig.suptitle(
        "Tổng quan phân bố nhãn cảm xúc, chủ đề và dòng thời gian trên Corona NLP (n = 3.798)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_05_eda_labels_timeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_sample_tweets(preds: pd.DataFrame) -> None:
    """Fig 06: 3 real illustrative tweets from Corona_NLP_test.csv with A vs B prediction."""
    fig, ax = plt.subplots(figsize=(12.5, 4.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.94,
        "MINH HỌA 3 MẪU DỮ LIỆU THỰC TẾ TỪ TẬP KIỂM THỬ CORONA NLP (n = 760)",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#1E3A8A",
    )

    sample_ids = [114, 145, 5]
    rows = []
    for rid in sample_ids:
        sub = preds[preds["review_id"] == rid]
        if len(sub) > 0:
            rows.append(sub.iloc[0])
    if len(rows) < 3:
        rows = [
            preds[preds["sentiment_3"] == "NEGATIVE"].iloc[0],
            preds[preds["sentiment_3"] == "POSITIVE"].iloc[0],
            preds[preds["sentiment_3"] == "NEUTRAL"].iloc[0],
        ]

    # Try fetching IDs from full dataset if one isn't in test split
    full_df = pd.read_csv(DATA_DIR / "corona_nlp_processed.csv")
    card_specs = [
        ("MẪU 1: PHỦ ĐỊNH & NHIỄU MÃ HÓA", "#FEF2F2", "#DC2626"),
        ("MẪU 2: TÍCH CỰC & MẤT EMOJI (??)", "#ECFDF5", "#059669"),
        ("MẪU 3: TRUNG LẬP / TIN TỨC", "#F8FAFC", "#475569"),
    ]
    display_rows = []
    for rid in [114, 145, 6]:
        m_test = preds[preds["review_id"] == rid]
        if len(m_test) > 0:
            display_rows.append((m_test.iloc[0], True))
        else:
            m_full = full_df[full_df["review_id"] == rid].iloc[0]
            display_rows.append((m_full, False))

    xs = [0.02, 0.35, 0.68]
    for x, (row, in_test), (header, fc, ec) in zip(xs, display_rows, card_specs):
        box = patches.FancyBboxPatch(
            (x, 0.06),
            0.295,
            0.80,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            linewidth=1.5,
            edgecolor=ec,
            facecolor=fc,
        )
        ax.add_patch(box)
        ax.text(x + 0.1475, 0.81, header, ha="center", va="center", fontsize=8.8, fontweight="bold", color=ec)
        meta_line = f"ID: {int(row['review_id'])} | Ngày: {row['tweet_date']} | {row['topic_group']}"
        ax.text(x + 0.1475, 0.73, meta_line, ha="center", va="center", fontsize=7.4, color="#334155")

        raw_txt = str(row["original_tweet"]).translate(C1_CP1252_MAP).replace("\r", " ").replace("\n", " ")
        raw_txt = " ".join(raw_txt.split())
        snippet = raw_txt[:142] + ("..." if len(raw_txt) > 142 else "")
        wrapped = "\n".join(textwrap.wrap(snippet, width=36))
        ax.text(x + 0.012, 0.50, wrapped, ha="left", va="center", fontsize=7.8, color="#0F172A")

        gold_line = f"Nhãn chuẩn: {row['sentiment_3']} ({row['sentiment_5']})"
        ax.text(x + 0.012, 0.25, gold_line, ha="left", va="center", fontsize=7.8, fontweight="bold", color="#0F172A")
        if in_test:
            ab_line = (
                f"LR Điều kiện A: {row['sentiment_3_logistic_regression_A']}\n"
                f"LR Điều kiện B: {row['sentiment_3_logistic_regression_B']}"
            )
        else:
            ab_line = f"Tập: {row['split']} | Phủ định: {row['has_negation']}\nEmoji lỗi: {row['has_corrupted_emoji']}"
        ax.text(x + 0.012, 0.13, ab_line, ha="left", va="center", fontsize=7.8, color="#1E293B")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_06_sample_tweets.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_confusion_matrices(results: dict[str, Any]) -> None:
    """Fig 07: Confusion matrices for Support Vector Machine Condition A vs B (3-class)."""
    res3 = results["tasks"]["sentiment_3"]
    labels = res3["labels"]
    cm_a = np.array(res3["condition_a"]["Support Vector Machine"]["confusion_matrix"])
    cm_b = np.array(res3["condition_b"]["Support Vector Machine"]["confusion_matrix"])
    acc_a = res3["condition_a"]["Support Vector Machine"]["accuracy"]
    acc_b = res3["condition_b"]["Support Vector Machine"]["accuracy"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), dpi=300)
    for ax, cm, title, cmap in [
        (axes[0], cm_a, f"SVM (LinearSVC) — Điều kiện A (Văn bản thô)\nAccuracy = {acc_a:.2f}%", "Blues"),
        (axes[1], cm_b, f"SVM (LinearSVC) — Điều kiện B (Chuẩn hóa NLP)\nAccuracy = {acc_b:.2f}%", "Greens"),
    ]:
        ax.imshow(cm, interpolation="nearest", cmap=cmap)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        tick_marks = np.arange(len(labels))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_ylabel("Nhãn thực tế (Ground Truth)", fontsize=9.5)
        ax.set_xlabel("Nhãn dự đoán (Predicted)", fontsize=9.5)
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}",
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="white" if cm[i, j] > thresh else "#0F172A",
                )

    fig.suptitle(
        "Ma trận nhầm lẫn trên tập kiểm thử độc lập (n = 760, bài toán 3 lớp cực tính)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_07_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_comparison_chart(results: dict[str, Any], task_key: str, out_name: str, title: str) -> None:
    """Fig 08 / 09: Condition A vs Condition B comparison bar charts for all 5 models."""
    comp = results["tasks"][task_key]["comparison"]
    models = [c["model"].replace("Multi-Layer Perceptron", "MLP\n(Neural Net)").replace("Support Vector Machine", "SVM\n(Linear)").replace("Logistic Regression", "Logistic\nRegression").replace("Random Forest", "Random\nForest") for c in comp]
    acc_a = [c["acc_a"] for c in comp]
    acc_b = [c["acc_b"] for c in comp]
    mf1_a = [c["macro_f1_a"] for c in comp]
    mf1_b = [c["macro_f1_b"] for c in comp]
    deltas = [c["delta_acc"] for c in comp]

    x = np.arange(len(models))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    b1 = ax.bar(x - 1.5 * width, acc_a, width, label="Accuracy — Điều kiện A (Thô)", color="#93C5FD")
    b2 = ax.bar(x - 0.5 * width, acc_b, width, label="Accuracy — Điều kiện B (Chuẩn hóa)", color="#1D4ED8")
    b3 = ax.bar(x + 0.5 * width, mf1_a, width, label="Macro-F1 — Điều kiện A (Thô)", color="#A7F3D0")
    b4 = ax.bar(x + 1.5 * width, mf1_b, width, label="Macro-F1 — Điều kiện B (Chuẩn hóa)", color="#059669")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6)

    top_y = max(max(acc_b), max(mf1_b)) + 5.5
    for idx, d in enumerate(deltas):
        ax.text(
            x[idx],
            top_y - 1.2,
            f"ΔAcc: {d:+.2f}%",
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=COLOR_GREEN if d >= 0 else COLOR_RED,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.5)
    ax.set_ylabel("Điểm số đánh giá (%)", fontsize=10.5)
    ax.set_ylim(25, top_y + 2.5)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=34)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=8.4,
        frameon=True,
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / out_name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_xai_top_features(results: dict[str, Any]) -> None:
    """Fig 10: Top global XAI feature weights for Logistic Regression Condition B."""
    top_xai = results["tasks"]["sentiment_3"]["top_xai_features"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), dpi=300)

    specs = [
        ("NEGATIVE", "Đặc trưng đẩy mạnh lớp NEGATIVE", COLOR_RED),
        ("NEUTRAL", "Đặc trưng đẩy mạnh lớp NEUTRAL", COLOR_SLATE),
        ("POSITIVE", "Đặc trưng đẩy mạnh lớp POSITIVE", COLOR_GREEN),
    ]
    for ax, (cls, title, color) in zip(axes, specs):
        items = top_xai[cls][:10]
        feats = [it["feature"] for it in reversed(items)]
        weights = [it["weight"] for it in reversed(items)]
        bars = ax.barh(feats, weights, color=color, alpha=0.88)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Trọng số hồi quy (w)", fontsize=9.5)
        max_w = max(weights) if weights else 1.0
        ax.set_xlim(0, max_w * 1.22)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for b, w in zip(bars, weights):
            ax.text(w + max_w * 0.02, b.get_y() + b.get_height() / 2, f"{w:.2f}", va="center", fontsize=8)

    fig.suptitle(
        "Giải thích mô hình (Explainable AI): Top 10 từ khóa/cụm từ có trọng số lớn nhất trong Logistic Regression (Điều kiện B)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_10_xai_top_features.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all() -> None:
    """Generate all analytical and architectural figures into figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df, preds, results = load_artifacts()
    draw_pipeline_diagram(results)
    draw_architecture_diagram()
    draw_eda_length(df, results)
    draw_eda_ngrams_hashtags(results)
    draw_eda_labels_timeline(results)
    draw_sample_tweets(preds)
    draw_confusion_matrices(results)
    draw_comparison_chart(
        results,
        "sentiment_3",
        "fig_08_models_comparison_3class.png",
        "Đối sánh 5 mô hình ML trên bài toán 3 lớp cực tính (Điều kiện A vs Điều kiện B, n = 760)",
    )
    draw_comparison_chart(
        results,
        "sentiment_5",
        "fig_09_models_comparison_5class.png",
        "Đối sánh 5 mô hình ML trên bài toán 5 lớp cường độ chi tiết (Điều kiện A vs Điều kiện B, n = 760)",
    )
    draw_xai_top_features(results)
    print(f"Generated 10 figures in {FIG_DIR}")


if __name__ == "__main__":
    generate_all()
