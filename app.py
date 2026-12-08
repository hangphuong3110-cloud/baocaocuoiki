"""TextSense NLP — Interactive Web Application for Corona NLP Text Classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score

from src.inference import (
    load_experimental_results,
    load_model_bundles,
    predict_batch_ab,
    predict_single_ab,
)
from src.text_features import SENTIMENT_3_ORDER, SENTIMENT_5_ORDER, SENTIMENT_5_TO_3

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
ASSETS_DIR = ROOT_DIR / "assets"

st.set_page_config(
    page_title="TextSense NLP — Phân loại Cảm xúc Văn bản Corona NLP",
    page_icon=":material/psychology:",
    layout="wide",
)

PRESET_EXAMPLES: dict[str, dict[str, str]] = {
    "Tích trữ & Phủ định (ID 114 — Thực tế Corona NLP)": {
        "text": "I don’t understand the run on toilet paper. You would think that you’d stock up on food first. Without food, you won’t need the toilet paper. #coronavirus",
        "gold_3": "NEGATIVE",
        "gold_5": "Negative",
        "note": "Chứa phủ định kép (don't, without, won't) — dễ bị mô hình từ vựng thô đoán nhầm.",
    },
    "Khuyến cáo Y tế có phủ định (ID 190 — Thực tế Corona NLP)": {
        "text": "People. If you are coughing or feeling sick stay at home. Do not go to the grocery store. Do not go to work. Please. #COVID19",
        "gold_3": "NEGATIVE",
        "gold_5": "Negative",
        "note": "Chứa cụm phủ định 'Do not go'; điều kiện A thường đoán lệch sang POSITIVE do từ 'please'.",
    },
    "Mua sắm trực tuyến & Mất Emoji (ID 145 — Thực tế Corona NLP)": {
        "text": "#CancelEverything is #trending due to #COVID19 #coronavirus, so it looks like shopping online and reading books is in ?? https://t.co/jYrZ5zIhSg",
        "gold_3": "POSITIVE",
        "gold_5": "Positive",
        "note": "Emoji bị chuyển thành '??' và chứa hashtag ghép #CancelEverything, #COVID19.",
    },
    "Giá xăng giảm — Tin tức trung lập (ID 6 — Thực tế Corona NLP)": {
        "text": "Do you remember the last time you paid $2.99 a gallon for regular gas in Los Angeles? Prices at the pump are going down. A look at how the #coronavirus is impacting prices.",
        "gold_3": "NEUTRAL",
        "gold_5": "Neutral",
        "note": "Văn phong báo chí mang tính thông tin trung lập về giá nhiên liệu.",
    },
    "Tăng giá nước rửa tay — Phản ứng hỗn hợp (ID 2 — Thực tế Corona NLP)": {
        "text": "When I couldn't find hand sanitizer at Fred Meyer, I turned to #Amazon. But $114.97 for a 2 pack of Purell??!! Check out how #coronavirus concerns are driving up prices.",
        "gold_3": "POSITIVE (nhãn gốc tập dữ liệu)",
        "gold_5": "Positive (nhãn gốc)",
        "note": "Ca khó kinh điển minh họa nhiễu gán nhãn cộng đồng & dấu câu cảm thán '??!!'.",
    },
}

SENTIMENT_COLOR_MAP = {
    "NEGATIVE": "red",
    "Extremely Negative": "red",
    "Negative": "orange",
    "NEUTRAL": "gray",
    "Neutral": "gray",
    "POSITIVE": "green",
    "Positive": "green",
    "Extremely Positive": "blue",
}


@st.cache_resource(max_entries=1)
def get_bundles() -> dict[str, dict[str, Any]]:
    return load_model_bundles()


@st.cache_data(max_entries=4)
def get_results() -> dict[str, Any]:
    return load_experimental_results()


@st.cache_data(max_entries=4)
def get_processed_df() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "corona_nlp_processed.csv")


@st.cache_data(max_entries=4)
def get_predictions_df() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "predictions.csv")


def _sentiment_badge(label: str) -> str:
    color = SENTIMENT_COLOR_MAP.get(label, "blue")
    return f":{color}-badge[{label}]"


def _prob_chart(prob_map: dict[str, float], alt_text: str) -> alt.Chart:
    prob_df = pd.DataFrame(
        [{"Lớp": k, "Xác suất": round(v * 100.0, 2)} for k, v in prob_map.items()]
    )
    return (
        alt.Chart(prob_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Xác suất:Q", scale=alt.Scale(domain=[0, 100]), title="Độ tin cậy (%)"),
            y=alt.Y("Lớp:N", sort=list(prob_map.keys()), title=None),
            color=alt.Color("Lớp:N", legend=None),
            tooltip=["Lớp", alt.Tooltip("Xác suất:Q", format=".2f")],
        )
        .properties(height=150)
    )


def _confusion_heatmap(cm: list[list[int]], labels: list[str], title: str) -> alt.LayerChart:
    rows = []
    for i, actual in enumerate(labels):
        for j, pred in enumerate(labels):
            rows.append({"Thực tế": actual, "Dự đoán": pred, "Số mẫu": int(cm[i][j])})
    cm_df = pd.DataFrame(rows)
    base = alt.Chart(cm_df).encode(
        x=alt.X("Dự đoán:N", sort=labels, title="Nhãn dự đoán"),
        y=alt.Y("Thực tế:N", sort=labels, title="Nhãn thực tế"),
    )
    rect = base.mark_rect().encode(
        color=alt.Color("Số mẫu:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=["Thực tế", "Dự đoán", "Số mẫu"],
    )
    text = base.mark_text(fontWeight="bold", fontSize=13).encode(
        text="Số mẫu:Q",
        color=alt.condition(
            alt.datum["Số mẫu"] > max(1, max(r["Số mẫu"] for r in rows) * 0.5),
            alt.value("white"),
            alt.value("#0F172A"),
        ),
    )
    return (rect + text).properties(title=title, height=270)


def _on_preset_change() -> None:
    choice = st.session_state.preset_choice
    if choice in PRESET_EXAMPLES:
        st.session_state.input_tweet = PRESET_EXAMPLES[choice]["text"]


bundles = get_bundles()
results = get_results()
eda = results["eda"]
err_stats = results["error_analysis"]

st.session_state.setdefault("preset_choice", list(PRESET_EXAMPLES.keys())[0])
st.session_state.setdefault("input_tweet", PRESET_EXAMPLES[st.session_state.preset_choice]["text"])
st.session_state.setdefault("batch_source_df", None)

with st.sidebar:
    logo_path = ASSETS_DIR / "qnu_logo.png"
    if logo_path.exists():
        st.image(
            str(logo_path),
            width=96,
            alt="Biểu trưng Trường Đại học Quy Nhơn",
        )
    st.subheader("TextSense NLP", anchor=False)
    st.caption("Hệ thống Thực nghiệm Phân loại Văn bản & Giải thích XAI")
    with st.container(border=True):
        st.markdown(
            "**Sinh viên:** Nguyễn Thị Phương Hằng\n\n"
            "**Mã sinh viên:** `4651130050`\n\n"
            "**Lớp:** Sư phạm Tin học K46\n\n"
            "**GVHD:** TS. Lê Quang Hùng\n\n"
            "**Đơn vị:** Trường ĐH Quy Nhơn"
        )
    st.subheader("Cấu hình thí nghiệm", anchor=False)
    task_label = st.segmented_control(
        "Bài toán phân loại",
        ["3 lớp cực tính", "5 lớp cường độ"],
        default="3 lớp cực tính",
        key="task_mode",
        width="stretch",
    )
    task_key = "sentiment_3" if task_label != "5 lớp cường độ" else "sentiment_5"
    model_options = [row["model"] for row in results["tasks"][task_key]["comparison"]]
    default_model = "Support Vector Machine" if task_key == "sentiment_3" else "Random Forest"
    selected_model = st.selectbox(
        "Thuật toán suy luận trực tiếp",
        model_options,
        index=model_options.index(default_model),
        key="selected_model",
    )
    with st.container(border=True):
        st.markdown(
            f"**Bộ dữ liệu:** Corona NLP (Kaggle)\n\n"
            f"**Quy mô:** {eda['total_samples']:,} tweet "
            f"({eda['train_samples']:,} train / {eda['test_samples']} test)\n\n"
            f"**Thời gian:** {eda['date_min']} đến {eda['date_max']}"
        )

st.title(":material/psychology: TextSense NLP: Phân loại Cảm xúc Văn bản Mạng xã hội", anchor=False)
st.caption(
    "Đối sánh thực nghiệm giữa biểu diễn văn bản thô (Điều kiện A) và chuẩn hóa NLP đa đặc trưng "
    "(Điều kiện B) trên 5 thuật toán Học máy, tích hợp giải thích XAI và chuẩn hóa đầu ra JSON."
)

task_data = results["tasks"][task_key]
best_row = max(task_data["comparison"], key=lambda r: r["acc_b"])
sel_row = next(r for r in task_data["comparison"] if r["model"] == selected_model)

kpi_cols = st.columns(4)
kpi_cols[0].metric(
    "Tổng mẫu Corona NLP",
    f"{eda['total_samples']:,}",
    f"{eda['test_samples']} mẫu kiểm thử (20%)",
    border=True,
    height="stretch",
)
kpi_cols[1].metric(
    f"Accuracy ({selected_model})",
    f"{sel_row['acc_b']:.2f}%",
    f"{sel_row['delta_acc']:+.2f}% vs Điều kiện A",
    border=True,
    height="stretch",
)
kpi_cols[2].metric(
    f"Macro-F1 ({selected_model})",
    f"{sel_row['macro_f1_b']:.2f}%",
    f"{sel_row['delta_macro_f1']:+.2f}% vs Điều kiện A",
    border=True,
    height="stretch",
)
best_short = (
    best_row["model"]
    .replace("Support Vector Machine", "SVM")
    .replace("Logistic Regression", "Logistic Reg.")
    .replace("Multi-Layer Perceptron", "MLP")
)
kpi_cols[3].metric(
    f"Dẫn đầu ({task_label})",
    f"{best_row['acc_b']:.2f}%",
    f"{best_short} ({best_row['delta_acc']:+.2f}%)",
    border=True,
    height="stretch",
)

tab_predict, tab_compare, tab_eda, tab_batch = st.tabs(
    [
        ":material/bolt: Dự đoán Đơn lẻ & XAI",
        ":material/compare_arrows: Đối sánh A vs B (5 ML)",
        ":material/analytics: Ma trận Nhầm lẫn & EDA",
        ":material/upload_file: Kiểm thử theo Lô CSV",
    ],
    key="main_tabs",
    on_change="rerun",
    bind="query-params",
)

if tab_predict.open:
    with tab_predict:
        with st.container(border=True):
            ctrl_col1, ctrl_col2 = st.columns([2, 1], vertical_alignment="bottom")
            with ctrl_col1:
                preset = st.selectbox(
                    "Chọn kịch bản mẫu thực tế từ Corona NLP",
                    list(PRESET_EXAMPLES.keys()),
                    key="preset_choice",
                    on_change=_on_preset_change,
                )
            with ctrl_col2:
                analyze_clicked = st.button(
                    "Phân tích đối sánh A vs B",
                    type="primary",
                    icon=":material/play_arrow:",
                    width="stretch",
                    key="run_predict_btn",
                )
            if preset in PRESET_EXAMPLES:
                info = PRESET_EXAMPLES[preset]
                st.caption(
                    f":material/info: **Nhãn chuẩn tham chiếu:** `{info['gold_3']}` / `{info['gold_5']}` — {info['note']}"
                )
            tweet_input = st.text_area(
                "Nội dung văn bản / Tweet tiếng Anh cần phân loại",
                height=105,
                key="input_tweet",
                placeholder="Nhập một câu nhận xét hoặc tweet bằng tiếng Anh...",
            )

        if not tweet_input.strip():
            st.warning("Vui lòng nhập nội dung văn bản để thực hiện phân loại.", icon=":material/warning:")
        else:
            out = predict_single_ab(
                tweet_input,
                selected_model,
                bundles["sentiment_3"],
                bundles["sentiment_5"],
                task_key=task_key,
            )
            col_a, col_b = st.columns(2)
            with col_a:
                with st.container(border=True):
                    st.subheader(":material/text_fields: Điều kiện A: Văn bản thô", anchor=False)
                    st.caption("Đầu vào: Chuỗi gốc (giữ URL, @mention, nhiễu ký tự) -> TF-IDF Unigram 500 chiều")
                    lbl_a = out["condition_a"]["label"]
                    conf_a = out["condition_a"]["confidence"] * 100.0
                    st.markdown(f"**Nhãn dự đoán:** {_sentiment_badge(lbl_a)} — Độ tin cậy: **{conf_a:.1f}%**")
                    st.altair_chart(
                        _prob_chart(out["condition_a"]["probabilities"], "Phân phối xác suất Điều kiện A"),
                        alt="Biểu đồ xác suất dự đoán của mô hình dưới Điều kiện A",
                    )
                    st.markdown("**Văn bản sau xử lý tối thiểu:**")
                    st.code(tweet_input.lower().strip()[:260], language="text")

            with col_b:
                with st.container(border=True):
                    st.subheader(":material/auto_fix_high: Điều kiện B: Chuẩn hóa NLP + Đặc trưng", anchor=False)
                    st.caption("Đầu vào: Khôi phục CP1252, giữ phủ định, tách hashtag -> 3.511 chiều")
                    lbl_b = out["condition_b"]["label"]
                    conf_b = out["condition_b"]["confidence"] * 100.0
                    st.markdown(f"**Nhãn dự đoán:** {_sentiment_badge(lbl_b)} — Độ tin cậy: **{conf_b:.1f}%**")
                    st.altair_chart(
                        _prob_chart(out["condition_b"]["probabilities"], "Phân phối xác suất Điều kiện B"),
                        alt="Biểu đồ xác suất dự đoán của mô hình dưới Điều kiện B",
                    )
                    flags = out["flags"]
                    st.markdown(
                        f"**Chủ đề:** :blue-badge[{out['topic_group']}]  "
                        f"**Phủ định:** `{flags['has_negation']}`  "
                        f"**Emoji lỗi (??):** `{flags['has_corrupted_emoji']}`"
                    )
                    st.code(out["clean_text"][:260], language="text")

            xai_col, json_col = st.columns(2)
            with xai_col:
                with st.container(border=True):
                    st.subheader(":material/lightbulb: Giải thích đặc trưng (XAI)", anchor=False)
                    st.caption(f"Nguồn giải thích: {out['condition_b']['xai_source']}")
                    tokens = out["condition_b"]["xai_tokens"]
                    if tokens:
                        tok_df = pd.DataFrame(tokens)
                        tok_df["Hướng tác động"] = tok_df["contribution"].apply(
                            lambda v: "Ủng hộ nhãn" if v >= 0 else "Đối nghịch nhãn"
                        )
                        xai_chart = (
                            alt.Chart(tok_df)
                            .mark_bar(cornerRadiusEnd=4)
                            .encode(
                                x=alt.X("contribution:Q", title="Đóng góp tuyến tính (w · tf-idf)"),
                                y=alt.Y("token:N", sort="-x", title="Từ khóa / Cụm từ"),
                                color=alt.Color("Hướng tác động:N"),
                                tooltip=["token", alt.Tooltip("contribution:Q", format=".4f")],
                            )
                            .properties(height=230)
                        )
                        st.altair_chart(
                            xai_chart,
                            alt="Biểu đồ đóng góp từ khóa giải thích XAI cho dự đoán Điều kiện B",
                        )
                    else:
                        st.info("Không tìm thấy từ khóa trong từ điển TF-IDF để giải thích.", icon=":material/info:")

            with json_col:
                with st.container(border=True):
                    st.subheader(":material/data_object: Đầu ra JSON chuẩn hóa", anchor=False)
                    st.caption("Áp dụng kiểm định schema JSON theo đề xuất Maiti et al. (2025)")
                    val_res = out["validation"]
                    if val_res["parse_ok"]:
                        st.badge("parse_ok = True (Schema hợp lệ)", icon=":material/check_circle:", color="green")
                    else:
                        st.badge(f"parse_ok = False: {val_res['error']}", icon=":material/error:", color="red")
                    st.json(out["structured_json"])
                    if out["structured_json"]["uncertainty"]:
                        st.warning(
                            "Cờ `uncertainty = True` được bật do độ tin cậy thấp, câu ngắn hoặc có dấu hiệu ký tự emoji bị mất (`??`).",
                            icon=":material/warning:",
                        )

if tab_compare.open:
    with tab_compare:
        comp_df = pd.DataFrame(task_data["comparison"])
        st.subheader(f"Bảng đối sánh định lượng 5 mô hình ML — {task_label} (n = {eda['test_samples']})", anchor=False)
        st.dataframe(
            comp_df,
            hide_index=True,
            alt="Bảng đối sánh Accuracy, Macro-F1 và Weighted-F1 giữa Điều kiện A và B cho 5 mô hình",
            column_config={
                "model": st.column_config.TextColumn("Mô hình", pinned=True),
                "acc_a": st.column_config.NumberColumn("Acc A", format="%.2f%%"),
                "acc_b": st.column_config.NumberColumn("Acc B", format="%.2f%%"),
                "delta_acc": st.column_config.NumberColumn("Δ Acc", format="%+.2f%%"),
                "macro_f1_a": st.column_config.NumberColumn("Macro-F1 A", format="%.2f%%"),
                "macro_f1_b": st.column_config.NumberColumn("Macro-F1 B", format="%.2f%%"),
                "delta_macro_f1": st.column_config.NumberColumn("Δ M-F1", format="%+.2f%%"),
                "weighted_f1_a": st.column_config.NumberColumn("W-F1 A", format="%.2f%%"),
                "weighted_f1_b": st.column_config.NumberColumn("W-F1 B", format="%.2f%%"),
                "delta_weighted_f1": st.column_config.NumberColumn("Δ W-F1", format="%+.2f%%"),
            },
        )

        short_map = {
            "Logistic Regression": "Logistic Reg.",
            "Support Vector Machine": "SVM",
            "Random Forest": "Random Forest",
            "Naive Bayes": "Naive Bayes",
            "Multi-Layer Perceptron": "MLP",
        }
        comp_plot = comp_df.copy()
        comp_plot["model_short"] = comp_plot["model"].map(lambda m: short_map.get(m, m))

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            with st.container(border=True):
                acc_melt = comp_plot.melt(
                    id_vars="model_short",
                    value_vars=["acc_a", "acc_b"],
                    var_name="Điều kiện",
                    value_name="Accuracy (%)",
                )
                acc_melt["Điều kiện"] = acc_melt["Điều kiện"].map(
                    {"acc_a": "Điều kiện A (Thô)", "acc_b": "Điều kiện B (Chuẩn hóa)"}
                )
                acc_chart = (
                    alt.Chart(acc_melt)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X(
                            "model_short:N",
                            title="Thuật toán",
                            axis=alt.Axis(labelAngle=-15, labelOverlap=False),
                        ),
                        xOffset="Điều kiện:N",
                        y=alt.Y("Accuracy (%):Q", scale=alt.Scale(zero=False)),
                        color="Điều kiện:N",
                        tooltip=["model_short", "Điều kiện", alt.Tooltip("Accuracy (%):Q", format=".2f")],
                    )
                    .properties(title="So sánh Accuracy: Điều kiện A vs B", height=300)
                )
                st.altair_chart(acc_chart, alt="Biểu đồ so sánh Accuracy giữa Điều kiện A và B")

        with chart_col2:
            with st.container(border=True):
                f1_melt = comp_plot.melt(
                    id_vars="model_short",
                    value_vars=["macro_f1_a", "macro_f1_b"],
                    var_name="Điều kiện",
                    value_name="Macro-F1 (%)",
                )
                f1_melt["Điều kiện"] = f1_melt["Điều kiện"].map(
                    {"macro_f1_a": "Điều kiện A (Thô)", "macro_f1_b": "Điều kiện B (Chuẩn hóa)"}
                )
                f1_chart = (
                    alt.Chart(f1_melt)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X(
                            "model_short:N",
                            title="Thuật toán",
                            axis=alt.Axis(labelAngle=-15, labelOverlap=False),
                        ),
                        xOffset="Điều kiện:N",
                        y=alt.Y("Macro-F1 (%):Q", scale=alt.Scale(zero=False)),
                        color="Điều kiện:N",
                        tooltip=["model_short", "Điều kiện", alt.Tooltip("Macro-F1 (%):Q", format=".2f")],
                    )
                    .properties(title="So sánh Macro-F1: Điều kiện A vs B", height=300)
                )
                st.altair_chart(f1_chart, alt="Biểu đồ so sánh Macro-F1 giữa Điều kiện A và B")

        st.info(
            "Trên bài toán 3 lớp cực tính, việc khôi phục ký tự CP1252, tách hashtag CamelCase và bổ sung "
            "đặc trưng từ điển/phủ định (Điều kiện B) giúp cải thiện đồng loạt cả 5 thuật toán (SVM tăng "
            "+6,45% lên 68,16%; MLP tăng +8,11% Macro-F1). Trên bài toán 5 lớp cường độ, độ chính xác chỉ đạt "
            "~40–45% do ranh giới mờ giữa mức độ thường và cực đoan, củng cố vai trò của mô hình ngữ cảnh sâu.",
            title="Nhận xét thực nghiệm chính",
            icon=":material/insights:",
        )

if tab_eda.open:
    with tab_eda:
        st.subheader(f"Ma trận nhầm lẫn & Chi tiết từng lớp — {selected_model} ({task_label})", anchor=False)
        labels_order = task_data["labels"]
        cm_a = task_data["condition_a"][selected_model]["confusion_matrix"]
        cm_b = task_data["condition_b"][selected_model]["confusion_matrix"]

        cm_col1, cm_col2 = st.columns(2)
        with cm_col1:
            with st.container(border=True):
                st.altair_chart(
                    _confusion_heatmap(
                        cm_a,
                        labels_order,
                        f"Điều kiện A (Acc {task_data['condition_a'][selected_model]['accuracy']:.2f}%)",
                    ),
                    alt="Ma trận nhầm lẫn của mô hình dưới Điều kiện A",
                )
        with cm_col2:
            with st.container(border=True):
                st.altair_chart(
                    _confusion_heatmap(
                        cm_b,
                        labels_order,
                        f"Điều kiện B (Acc {task_data['condition_b'][selected_model]['accuracy']:.2f}%)",
                    ),
                    alt="Ma trận nhầm lẫn của mô hình dưới Điều kiện B",
                )

        per_cls_rows = []
        pc_b = task_data["condition_b"][selected_model]["per_class"]
        for lbl in labels_order:
            row_stats = pc_b[lbl]
            per_cls_rows.append(
                {
                    "Lớp nhãn": lbl,
                    "Precision (%)": row_stats["precision"],
                    "Recall (%)": row_stats["recall"],
                    "F1-score (%)": row_stats["f1"],
                    "Số mẫu kiểm thử": row_stats["support"],
                }
            )
        st.dataframe(
            pd.DataFrame(per_cls_rows),
            hide_index=True,
            alt="Bảng Precision, Recall và F1-score theo từng lớp trên tập kiểm thử",
        )

        st.subheader("Phân tích Khám phá Dữ liệu (EDA — 3.798 mẫu Corona NLP)", anchor=False)
        eda_col1, eda_col2 = st.columns(2)
        with eda_col1:
            with st.container(border=True):
                s5_df = pd.DataFrame(
                    [
                        {"Cảm xúc": k, "Số lượng": v}
                        for k, v in eda["sentiment_5_distribution"].items()
                    ]
                )
                st.altair_chart(
                    alt.Chart(s5_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Cảm xúc:N", sort=SENTIMENT_5_ORDER),
                        y=alt.Y("Số lượng:Q"),
                        color="Cảm xúc:N",
                        tooltip=["Cảm xúc", "Số lượng"],
                    )
                    .properties(title="Phân bố 5 lớp cảm xúc gốc", height=260),
                    alt="Biểu đồ phân bố 5 lớp cảm xúc gốc trong tập dữ liệu Corona NLP",
                )
        with eda_col2:
            with st.container(border=True):
                tl_df = pd.DataFrame(eda["daily_timeline"])
                tl_melt = tl_df.melt(
                    id_vars="tweet_date_iso",
                    value_vars=SENTIMENT_3_ORDER,
                    var_name="Cực tính",
                    value_name="Số tweet",
                )
                st.altair_chart(
                    alt.Chart(tl_melt)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("tweet_date_iso:N", title="Ngày (03/2020)"),
                        y=alt.Y("Số tweet:Q"),
                        color="Cực tính:N",
                        tooltip=["tweet_date_iso", "Cực tính", "Số tweet"],
                    )
                    .properties(title="Xu hướng cảm xúc theo ngày (02–16/03/2020)", height=260),
                    alt="Biểu đồ đường xu hướng số lượng tweet theo 3 nhóm cảm xúc qua từng ngày",
                )

        ngram_mode = st.segmented_control(
            "Khám phá từ vựng nổi bật",
            ["Top Unigrams", "Top Bigrams", "Top Hashtags"],
            default="Top Unigrams",
            key="eda_ngram_mode",
        )
        if ngram_mode == "Top Bigrams":
            freq_df = pd.DataFrame(eda["top_bigrams"][:15]).rename(columns={"term": "Cụm từ", "count": "Tần suất"})
        elif ngram_mode == "Top Hashtags":
            freq_df = pd.DataFrame(eda["top_hashtags"][:15]).rename(columns={"tag": "Cụm từ", "count": "Tần suất"})
        else:
            freq_df = pd.DataFrame(eda["top_unigrams"][:15]).rename(columns={"term": "Cụm từ", "count": "Tần suất"})

        st.altair_chart(
            alt.Chart(freq_df)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("Tần suất:Q"),
                y=alt.Y("Cụm từ:N", sort="-x"),
                tooltip=["Cụm từ", "Tần suất"],
            )
            .properties(title=f"Thống kê {ngram_mode} sau tiền xử lý", height=320),
            alt=f"Biểu đồ tần suất {ngram_mode} trong bộ dữ liệu Corona NLP",
        )

        with st.container(border=True):
            st.markdown("**Phân tích lỗi trên nhóm mẫu đặc thù (Logistic Regression, 3 lớp cực tính)**")
            err_c1, err_c2, err_c3 = st.columns(3)
            err_c1.metric(
                "Mẫu sửa đúng nhờ Điều kiện B",
                f"{err_stats['improved_A_to_B_count']} / {err_stats['test_total']}",
                "Đảo ngược dự đoán sai từ Điều kiện A",
                border=True,
                height="stretch",
            )
            err_c2.metric(
                "Độ chính xác nhóm chứa Phủ định",
                f"{err_stats['accuracy_on_negation_B']:.2f}%",
                f"{err_stats['accuracy_on_negation_B'] - err_stats['accuracy_on_negation_A']:+.2f}% vs Điều kiện A",
                border=True,
                height="stretch",
            )
            err_c3.metric(
                "Độ chính xác nhóm Emoji lỗi (??)",
                f"{err_stats['accuracy_on_corrupted_emoji_B']:.2f}%",
                f"{err_stats['accuracy_on_corrupted_emoji_B'] - err_stats['accuracy_on_corrupted_emoji_A']:+.2f}% vs Điều kiện A",
                border=True,
                height="stretch",
            )

if tab_batch.open:
    with tab_batch:
        st.subheader("Kiểm thử theo Lô (Batch CSV Evaluation)", anchor=False)
        st.caption("Tải lên tệp CSV bất kỳ (tối thiểu có cột `text` hoặc `original_tweet`) hoặc nạp nhanh 760 mẫu kiểm thử độc lập.")
        upload_col, btn_col = st.columns([2, 1], vertical_alignment="bottom")
        with upload_col:
            uploaded = st.file_uploader(
                "Tải tệp CSV cần kiểm thử",
                type=["csv"],
                key="batch_uploader",
            )
        with btn_col:
            if st.button(
                "Nạp tập kiểm thử (760 mẫu)",
                icon=":material/dataset:",
                width="stretch",
                key="load_test_csv_btn",
            ):
                st.session_state.batch_source_df = get_predictions_df()[
                    ["review_id", "tweet_date", "original_tweet", "sentiment_5", "sentiment_3"]
                ].copy()

        batch_df: pd.DataFrame | None = None
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded, encoding="utf-8", encoding_errors="replace")
        elif st.session_state.batch_source_df is not None:
            batch_df = st.session_state.batch_source_df

        if batch_df is not None:
            candidate_cols = [c for c in ("original_tweet", "OriginalTweet", "text", "review_content") if c in batch_df.columns]
            if not candidate_cols:
                st.error(
                    "Tệp CSV cần có ít nhất một cột văn bản: `original_tweet`, `OriginalTweet`, `text` hoặc `review_content`.",
                    icon=":material/error:",
                )
            else:
                text_col = candidate_cols[0]
                eval_df = predict_batch_ab(batch_df, text_col, selected_model, bundles[task_key])
                gold_col = None
                if task_key == "sentiment_3":
                    if "sentiment_3" in eval_df.columns:
                        gold_col = "sentiment_3"
                    elif "Sentiment" in eval_df.columns:
                        eval_df["sentiment_3"] = eval_df["Sentiment"].map(SENTIMENT_5_TO_3)
                        gold_col = "sentiment_3"
                else:
                    if "sentiment_5" in eval_df.columns:
                        gold_col = "sentiment_5"
                    elif "Sentiment" in eval_df.columns:
                        gold_col = "Sentiment"

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Số mẫu đã xử lý", f"{len(eval_df):,}", border=True, height="stretch")
                m2.metric(
                    "Số ca đổi nhãn A -> B",
                    f"{int(eval_df['changed_A_to_B'].sum()):,}",
                    border=True,
                    height="stretch",
                )
                if gold_col is not None and eval_df[gold_col].notna().all():
                    acc_batch_a = accuracy_score(eval_df[gold_col], eval_df["pred_condition_A"]) * 100.0
                    acc_batch_b = accuracy_score(eval_df[gold_col], eval_df["pred_condition_B"]) * 100.0
                    m3.metric("Accuracy Điều kiện A", f"{acc_batch_a:.2f}%", border=True, height="stretch")
                    m4.metric(
                        "Accuracy Điều kiện B",
                        f"{acc_batch_b:.2f}%",
                        f"{acc_batch_b - acc_batch_a:+.2f}%",
                        border=True,
                        height="stretch",
                    )
                else:
                    m3.metric("Mẫu có phủ định", f"{int(eval_df['has_negation'].sum()):,}", border=True, height="stretch")
                    m4.metric("Thuật toán", selected_model, border=True, height="stretch")

                only_changed = st.toggle("Chỉ hiển thị các mẫu có sự thay đổi nhãn giữa Điều kiện A và B", key="filter_changed")
                view_df = eval_df[eval_df["changed_A_to_B"]] if only_changed else eval_df
                display_cols = [c for c in ["review_id", text_col, "topic_group", gold_col, "pred_condition_A", "pred_condition_B", "changed_A_to_B"] if c and c in view_df.columns]
                st.dataframe(
                    view_df[display_cols].head(200),
                    hide_index=True,
                    alt="Bảng kết quả dự đoán theo lô so sánh Điều kiện A và Điều kiện B",
                )
                st.download_button(
                    "Tải xuống predictions_evaluated.csv",
                    data=eval_df.to_csv(index=False).encode("utf-8"),
                    file_name="predictions_evaluated.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="content",
                )
        else:
            st.info(
                "Hãy tải lên tệp CSV hoặc nhấn nút **Nạp tập kiểm thử (760 mẫu)** để chạy kiểm thử đối sánh A/B hàng loạt.",
                icon=":material/info:",
            )
