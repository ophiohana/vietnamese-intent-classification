from time import perf_counter

import pandas as pd
import streamlit as st

from src.inference.predict_nb import NBClassifier
from src.inference.predict_svm import SVMClassifier
from src.inference.predict_ann import ANNClassifier


# ==========================================
# 1. PAGE CONFIGURATION & CUSTOM CSS
# ==========================================

st.set_page_config(
    page_title="Vietnamese Intent Classification",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_CLASSES = {
    "Naive Bayes": NBClassifier,
    "SVM": SVMClassifier,
    "ANN": ANNClassifier
}

MODEL_META = {
    "Naive Bayes": {
        "color": "#059669",      # Emerald
        "bg_light": "#ECFDF5",
        "tag": "Probabilistic"
    },
    "SVM": {
        "color": "#D97706",      # Amber
        "bg_light": "#FFFBEB",
        "tag": "Linear Margin"
    },
    "ANN": {
        "color": "#4F46E5",      # Indigo
        "bg_light": "#EEF2FF",
        "tag": "Neural Network"
    }
}

SAMPLE_SENTENCES = [
    "Giá vé máy bay từ Hà Nội đi Đà Nẵng là bao nhiêu?",
    "Có chuyến bay nào khởi hành vào sáng mai không?",
    "Hãng hàng không nào bay thẳng đến Phú Quốc?",
    "Tôi muốn biết thời gian bay từ Tân Sơn Nhất ra Nội Bài."
]

st.markdown("""
<style>
    /* Nhập 2 font từ Google Fonts: Bungee (Đề mục & Nhãn kết quả) & Noto Serif (Nội dung) */
    @import url('https://fonts.googleapis.com/css2?family=Bungee&family=Noto+Serif:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap');

    /* Ẩn hoàn toàn Sidebar và nút mở Sidebar */
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }

    /* Font Noto Serif & nền trắng tổng thể (KHÔNG ép lên span để tránh lỗi đè icon Expander) */
    html, body, .stApp, p, label, input, textarea, button, li {
        font-family: 'Noto Serif', serif !important;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }

    [data-testid="stHeader"] {
        background-color: rgba(255, 255, 255, 0.92) !important;
    }

    /* Màu chữ tối mặc định cho các nhãn & nội dung trên nền trắng */
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] p {
        color: #0F172A !important;
    }

    [data-testid="stCaptionContainer"] p {
        color: #475569 !important;
    }

    /* Container chính căn giữa */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3.5rem;
        max-width: 1120px;
    }

    /* ==========================================
       HEADER: PHOATIS TO LÊN + TITLE BUNGEE + MÔ TẢ CĂN GIỮA
       ========================================== */
    .app-header {
        text-align: center !important;
        padding: 1.5rem 1rem 2rem 1rem;
        margin-bottom: 1.5rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .app-pill {
        display: inline-block;
        background: #EDF3EE;
        color: #3A5A40 !important;
        border: 1.5px solid #A3B18A;
        padding: 0.45rem 1.4rem;
        border-radius: 999px;
        font-family: 'Bungee', cursive !important;
        font-size: 1.05rem;
        letter-spacing: 0.05em;
        margin-bottom: 1rem;
    }
    .app-title {
        font-family: 'Bungee', cursive !important;
        font-size: 2.6rem;
        font-weight: 400;
        color: #3A5A40 !important;
        letter-spacing: 0.02em;
        margin: 0 0 0.85rem 0;
        line-height: 1.25;
        text-align: center !important;
    }
    .app-subtitle {
        font-family: 'Noto Serif', serif !important;
        font-size: 1.02rem;
        color: #334155 !important;
        max-width: 720px;
        margin: 0 auto !important;
        line-height: 1.65;
        text-align: center !important;
        display: block;
    }

    /* ==========================================
       CÁC ĐỀ MỤC DÙNG FONT BUNGEE, KHÔNG ICON
       ========================================== */
    .section-label {
        font-family: 'Bungee', cursive !important;
        font-size: 1.05rem;
        font-weight: 400;
        letter-spacing: 0.03em;
        color: #3A5A40 !important;
        margin-bottom: 0.85rem;
    }

    /* ==========================================
       CÁC NÚT & CONTROL NỀN XANH RÊU (#3A5A40), CHỮ TRẮNG (#FFFFFF)
       ========================================== */

    /* 1. Selectbox: Lựa chọn mô hình */
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background-color: #3A5A40 !important;
        border: 1px solid #2D4732 !important;
        border-radius: 10px !important;
    }
    [data-testid="stSelectbox"] div[data-baseweb="select"] * {
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }
    ul[data-baseweb="menu"] {
        background-color: #FFFFFF !important;
    }
    ul[data-baseweb="menu"] li {
        color: #0F172A !important;
    }
    ul[data-baseweb="menu"] li:hover {
        background-color: #EDF3EE !important;
        color: #2D4732 !important;
    }

    /* 2. Radio: Dữ liệu huấn luyện */
    [data-testid="stRadio"] > div[role="radiogroup"] {
        gap: 0.5rem;
    }
    [data-testid="stRadio"] > div[role="radiogroup"] label {
        background-color: #3A5A40 !important;
        border: 1px solid #2D4732 !important;
        border-radius: 10px !important;
        padding: 0.45rem 0.9rem !important;
        transition: background-color 0.15s ease;
    }
    [data-testid="stRadio"] > div[role="radiogroup"] label:hover {
        background-color: #2D4732 !important;
    }
    [data-testid="stRadio"] > div[role="radiogroup"] label *,
    [data-testid="stRadio"] > div[role="radiogroup"] label p {
        color: #FFFFFF !important;
        font-weight: 500 !important;
    }

    /* 3. Toàn bộ nút bấm (Mẫu 1, 2, 3, 4 & Phân loại ý định) */
    .stButton button,
    button[data-testid="stBaseButton-secondary"],
    button[data-testid="baseButton-secondary"] {
        background-color: #3A5A40 !important;
        color: #FFFFFF !important;
        border: 1px solid #2D4732 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.15s ease !important;
    }
    .stButton button *,
    .stButton button p,
    button[data-testid="stBaseButton-secondary"] p,
    button[data-testid="baseButton-secondary"] p {
        color: #FFFFFF !important;
    }
    .stButton button:hover,
    button[data-testid="stBaseButton-secondary"]:hover,
    button[data-testid="baseButton-secondary"]:hover {
        background-color: #2D4732 !important;
        border-color: #223626 !important;
        transform: translateY(-1px);
    }

    /* Nút chính: Phân loại ý định */
    button[data-testid="stBaseButton-primary"],
    button[data-testid="baseButton-primary"] {
        background-color: #2D4732 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.55rem 1.25rem !important;
        box-shadow: 0 4px 12px rgba(58, 90, 64, 0.25) !important;
    }
    button[data-testid="stBaseButton-primary"] p,
    button[data-testid="baseButton-primary"] p {
        font-family: 'Bungee', cursive !important;
        font-size: 0.95rem !important;
        color: #FFFFFF !important;
        letter-spacing: 0.03em !important;
    }
    button[data-testid="stBaseButton-primary"]:hover,
    button[data-testid="baseButton-primary"]:hover {
        background-color: #223626 !important;
        box-shadow: 0 6px 16px rgba(58, 90, 64, 0.35) !important;
    }

    /* ==========================================
       Ô NHẬP LIỆU & CHỮ VÍ DỤ (PLACEHOLDER) ĐẬM RÕ
       ========================================== */
    .stTextArea textarea {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
        border: 1.5px solid #94A3B8 !important;
        border-radius: 12px !important;
        padding: 0.85rem 1rem !important;
        font-size: 0.98rem !important;
    }
    .stTextArea textarea::placeholder {
        color: #334155 !important;
        opacity: 1 !important;
    }
    .stTextArea textarea:focus {
        background-color: #FFFFFF !important;
        border-color: #3A5A40 !important;
        box-shadow: 0 0 0 3px rgba(58, 90, 64, 0.14) !important;
    }

    /* ==========================================
       CARD KẾT QUẢ DỰ ĐOÁN
       ========================================== */
    .result-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.35rem 1.4rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        height: 100%;
    }
    .result-card:hover {
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.08);
        transform: translateY(-2px);
    }
    .card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .model-name {
        font-family: 'Bungee', cursive !important;
        font-size: 1.08rem;
        color: #0F172A !important;
    }
    .model-tag {
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
    }
    .intent-box {
        background: #F8FAFC;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 1rem;
        border-left: 4px solid #3A5A40;
    }
    .intent-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #475569 !important;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    /* Nhãn kết quả dự đoán dùng font Bungee */
    .intent-value {
        font-family: 'Bungee', cursive !important;
        font-size: 1.2rem;
        font-weight: 400;
        color: #0F172A !important;
        letter-spacing: 0.02em;
        word-break: break-word;
    }
    .score-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.85rem;
    }
    .score-label {
        font-size: 0.86rem;
        color: #475569 !important;
    }
    .score-value {
        font-size: 1.15rem;
        font-weight: 700;
    }
    .latency-badge {
        display: inline-block;
        font-size: 0.8rem;
        color: #334155 !important;
        background: #F1F5F9;
        padding: 0.22rem 0.65rem;
        border-radius: 6px;
    }

    /* Top-K List */
    .topk-title {
        font-family: 'Bungee', cursive !important;
        font-size: 0.8rem;
        letter-spacing: 0.04em;
        color: #475569 !important;
        margin: 1rem 0 0.65rem 0;
    }
    .topk-item {
        margin-bottom: 0.65rem;
    }
    .topk-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        font-size: 0.88rem;
        margin-bottom: 0.25rem;
        color: #1E293B !important;
    }
    .topk-rank {
        font-weight: 700;
        color: #475569 !important;
        margin-right: 0.35rem;
    }
    .topk-intent {
        font-family: 'Bungee', cursive !important;
        font-size: 0.82rem;
        color: #0F172A !important;
    }
    .topk-score {
        font-weight: 600;
        color: #0F172A !important;
    }
    .progress-track {
        width: 100%;
        height: 6px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
    }
    .progress-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* ==========================================
       Ô ĐỒNG THUẬN (XANH LÁ NHẠT) / KHÔNG ĐỒNG THUẬN (ĐỎ NHẠT)
       ========================================== */
    .consensus-box {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        font-weight: 500;
        margin-top: 1.25rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
        font-size: 0.96rem;
    }
    .consensus-agree {
        background-color: #DCFCE7 !important;
        border: 1.5px solid #86EFAC !important;
        color: #166534 !important;
    }
    .consensus-agree span, .consensus-agree strong {
        color: #166534 !important;
    }
    .consensus-intent {
        font-family: 'Bungee', cursive !important;
        font-size: 0.95rem;
        background: #FFFFFF;
        color: #166534 !important;
        padding: 0.15rem 0.55rem;
        border-radius: 6px;
        border: 1px solid #86EFAC;
        margin-left: 0.25rem;
    }
    .consensus-diff {
        background-color: #FEE2E2 !important;
        border: 1.5px solid #FCA5A5 !important;
        color: #991B1B !important;
    }
    .consensus-diff span, .consensus-diff strong {
        color: #991B1B !important;
    }

    /* Thanh thông số Dataset ngang */
    .dataset-strip {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 0.75rem;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }
    .dataset-pill {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        text-align: center;
    }
    .dataset-num {
        font-family: 'Bungee', cursive !important;
        font-size: 1.15rem;
        color: #3A5A40 !important;
    }
    .dataset-label {
        font-size: 0.78rem;
        color: #475569 !important;
        margin-top: 0.15rem;
    }

    /* Model Info Cards */
    .info-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        height: 100%;
    }
    .info-card h4 {
        font-family: 'Bungee', cursive !important;
        margin: 0 0 0.5rem 0;
        font-size: 0.98rem;
        color: #0F172A !important;
    }
    .info-card ul {
        margin: 0;
        padding-left: 1.15rem;
        font-size: 0.88rem;
        color: #334155 !important;
        line-height: 1.65;
    }
    .info-card li {
        color: #334155 !important;
    }

    /* Expander (Không đè chữ, giữ nguyên icon mũi tên chuẩn) */
    [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
    }
    [data-testid="stExpander"] summary {
        gap: 0.5rem !important;
    }
    [data-testid="stExpander"] summary p {
        font-family: 'Bungee', cursive !important;
        font-size: 0.92rem !important;
        color: #3A5A40 !important;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. LOAD MODEL
# ==========================================

@st.cache_resource
def load_classifier(model_name, train_version):
    classifier_class = MODEL_CLASSES[model_name]
    return classifier_class(train_version)


# ==========================================
# 3. DISPLAY PREDICTION
# ==========================================

def display_prediction(model_name, result, elapsed):
    is_svm = model_name == "SVM"
    meta = MODEL_META[model_name]

    score_key = "score" if is_svm else "probability"
    score_label = "Decision score" if is_svm else "Model probability"

    def format_score(value):
        if is_svm:
            return f"{value:.4f}"
        return f"{value:.2%}"

    predictions = result["top_predictions"]

    if is_svm and predictions:
        scores = [item[score_key] for item in predictions]
        min_s, max_s = min(scores), max(scores)
        span = (max_s - min_s) if max_s != min_s else 1.0

    topk_parts = []
    for rank, item in enumerate(predictions, start=1):
        val = item[score_key]
        if is_svm:
            pct = 100 if len(predictions) == 1 else max(12, int(((val - min_s) / span) * 88 + 12))
        else:
            pct = max(2, min(100, int(val * 100)))

        topk_parts.append(
            f'<div class="topk-item">'
            f'<div class="topk-row">'
            f'<span><span class="topk-rank">#{rank}</span><span class="topk-intent">{item["intent"]}</span></span>'
            f'<span class="topk-score">{format_score(val)}</span>'
            f'</div>'
            f'<div class="progress-track">'
            f'<div class="progress-fill" style="width: {pct}%; background: {meta["color"]};"></div>'
            f'</div>'
            f'</div>'
        )

    topk_html = "".join(topk_parts)

    card_html = (
        f'<div class="result-card" style="border-top: 4px solid {meta["color"]};">'
        f'<div class="card-header">'
        f'<div class="model-name">{model_name}</div>'
        f'<span class="model-tag" style="background: {meta["bg_light"]}; color: {meta["color"]};">{meta["tag"]}</span>'
        f'</div>'
        f'<div class="intent-box" style="border-left-color: {meta["color"]};">'
        f'<div class="intent-label">Predicted Intent</div>'
        f'<div class="intent-value">{result["predicted_intent"]}</div>'
        f'</div>'
        f'<div class="score-row">'
        f'<span class="score-label">{score_label}</span>'
        f'<span class="score-value" style="color: {meta["color"]};">{format_score(result[score_key])}</span>'
        f'</div>'
        f'<div style="margin-bottom: 0.5rem;">'
        f'<span class="latency-badge">{elapsed * 1000:.2f} ms</span>'
        f'</div>'
        f'<div class="topk-title">Top-{len(predictions)} Predictions</div>'
        f'{topk_html}'
        f'</div>'
    )

    st.markdown(card_html, unsafe_allow_html=True)


# ==========================================
# 4. HEADER (SINGLE-PAGE LAYOUT)
# ==========================================

st.markdown(
    '<div class="app-header">'
    '<div class="app-pill">PhoATIS • Aviation Domain NLP</div>'
    '<h1 class="app-title">Vietnamese Intent Classification</h1>'
    '<div class="app-subtitle">'
    'Phân loại ý định câu hỏi tiếng Việt trong lĩnh vực hàng không và so sánh trực quan giữa '
    '<strong>Naive Bayes</strong>, <strong>SVM</strong> và <strong>ANN</strong>.'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# 5. CONTROL BAR & INPUT WORKSPACE
# ==========================================

with st.container(border=True):
    st.markdown('<div class="section-label">Cấu hình suy luận</div>', unsafe_allow_html=True)

    cfg1, cfg2, cfg3 = st.columns([2, 2.2, 1.5], gap="medium")

    with cfg1:
        selection = st.selectbox(
            "Lựa chọn mô hình",
            [
                "So sánh cả ba mô hình",
                "Naive Bayes",
                "SVM",
                "ANN"
            ]
        )

    with cfg2:
        train_version = st.radio(
            "Dữ liệu huấn luyện",
            ["original", "clean"],
            horizontal=True,
            format_func=lambda x: (
                "Original Train" if x == "original" else "Clean Train"
            )
        )

    with cfg3:
        top_k = st.slider(
            "Top-K intent hiển thị",
            min_value=1,
            max_value=5,
            value=3
        )

    st.divider()

    if "input_sentence" not in st.session_state:
        st.session_state.input_sentence = ""

    st.markdown('<div class="section-label">Nhập câu hỏi hoặc chọn nhanh câu mẫu</div>', unsafe_allow_html=True)

    sample_cols = st.columns(len(SAMPLE_SENTENCES), gap="small")
    for idx, (col, sample) in enumerate(zip(sample_cols, SAMPLE_SENTENCES)):
        with col:
            if st.button(f"Mẫu {idx + 1}", key=f"sample_{idx}", use_container_width=True, help=sample):
                st.session_state.input_sentence = sample

    sentence = st.text_area(
        "Nhập câu tiếng Việt cần phân loại",
        key="input_sentence",
        placeholder="Ví dụ: Giá vé máy bay đi Đà Nẵng là bao nhiêu?",
        height=105,
        label_visibility="collapsed"
    )

    col_btn, col_hint = st.columns([1.8, 5], vertical_alignment="center")
    with col_btn:
        predict_clicked = st.button(
            "Phân loại ý định",
            type="primary",
            use_container_width=True
        )
    with col_hint:
        st.caption("Mô hình được huấn luyện trên tập dữ liệu PhoATIS (TF-IDF Unigram + Bigram, tối đa 5.000 đặc trưng).")


# ==========================================
# 6. PREDICTION RESULTS
# ==========================================

if predict_clicked:
    if not sentence.strip():
        st.warning("Vui lòng nhập câu cần phân loại hoặc chọn một câu mẫu ở trên.")
    else:
        if selection == "So sánh cả ba mô hình":
            selected_models = list(MODEL_CLASSES)
        else:
            selected_models = [selection]

        results = {}

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Kết quả dự đoán</div>', unsafe_allow_html=True)

        columns = st.columns(len(selected_models), gap="medium")

        for column, model_name in zip(columns, selected_models):
            with column:
                try:
                    with st.spinner(f"Đang chạy {model_name}..."):
                        classifier = load_classifier(model_name, train_version)
                        start = perf_counter()
                        result = classifier.predict(sentence, top_k=top_k)
                        elapsed = perf_counter() - start

                    results[model_name] = result
                    display_prediction(model_name, result, elapsed)

                except (FileNotFoundError, ValueError, RuntimeError) as error:
                    st.error(f"**{model_name}:** {error}")

        if len(selected_models) == 3 and len(results) == 3:
            predicted_intents = {
                result["predicted_intent"]
                for result in results.values()
            }

            if len(predicted_intents) == 1:
                agreed_intent = next(iter(predicted_intents))
                st.markdown(
                    f'<div class="consensus-box consensus-agree">'
                    f'<span><strong>Đồng thuận cao:</strong> Cả ba mô hình đều dự đoán cùng một intent là '
                    f'<span class="consensus-intent">{agreed_intent}</span></span>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="consensus-box consensus-diff">'
                    '<span><strong>Không đồng thuận:</strong> Các mô hình đưa ra dự đoán khác nhau. Hãy xem xét Top-K để đối chiếu thêm.</span>'
                    '</div>',
                    unsafe_allow_html=True
                )

        st.caption(
            "Lưu ý: Probability của Naive Bayes và ANN chưa được hiệu chỉnh xác suất. "
            "Decision score của SVM không phải xác suất và không thể so sánh trực tiếp với hai mô hình còn lại."
        )


# ==========================================
# 7. DATASET & MODEL INFORMATION
# ==========================================

st.markdown("<br>", unsafe_allow_html=True)

with st.expander("Thông tin Dataset PhoATIS & Kiến trúc các mô hình"):
    st.markdown(
        '<div class="dataset-strip">'
        '<div class="dataset-pill"><div class="dataset-num">4.478</div><div class="dataset-label">Original Train</div></div>'
        '<div class="dataset-pill"><div class="dataset-num">4.273</div><div class="dataset-label">Clean Train</div></div>'
        '<div class="dataset-pill"><div class="dataset-num">500</div><div class="dataset-label">Dev Set</div></div>'
        '<div class="dataset-pill"><div class="dataset-num">893</div><div class="dataset-label">Test Set</div></div>'
        '<div class="dataset-pill"><div class="dataset-num">24</div><div class="dataset-label">Training Intents</div></div>'
        '</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown(
            '<div class="info-card" style="border-top: 3px solid #059669;">'
            '<h4>Naive Bayes</h4>'
            '<ul>'
            '<li><strong>Thuật toán:</strong> Multinomial Naive Bayes</li>'
            '<li><strong>Alpha:</strong> 0.01</li>'
            '</ul>'
            '</div>',
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            '<div class="info-card" style="border-top: 3px solid #D97706;">'
            '<h4>SVM</h4>'
            '<ul>'
            '<li><strong>Thuật toán:</strong> LinearSVC</li>'
            '<li><strong>C:</strong> 0.5</li>'
            '<li><strong>Class weight:</strong> balanced</li>'
            '</ul>'
            '</div>',
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            '<div class="info-card" style="border-top: 3px solid #4F46E5;">'
            '<h4>ANN</h4>'
            '<ul>'
            '<li><strong>Hidden layers:</strong> 256, 128</li>'
            '<li><strong>Activation:</strong> ReLU</li>'
            '<li><strong>Dropout:</strong> 0.3</li>'
            '<li><strong>Optimizer:</strong> Adam (lr=0.001)</li>'
            '<li><strong>Weight decay:</strong> 0.0001</li>'
            '</ul>'
            '</div>',
            unsafe_allow_html=True
        )

st.markdown(
    '<div style="text-align: center; color: #64748B; font-size: 0.85rem; margin-top: 2.5rem;">'
    'Vietnamese Intent Classification — Artificial Intelligence Project'
    '</div>',
    unsafe_allow_html=True
)