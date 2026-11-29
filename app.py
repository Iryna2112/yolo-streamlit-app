import streamlit as st
from PIL import Image
from model import load_model, predict

st.set_page_config(
    page_title="YOLO Детектор об'єктів",
    page_icon="👁️",
    layout="wide"
)

st.markdown("""
<style>
    /* Градієнтний заголовок */
    .hero {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
    }
    .hero h1 {
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0 0 0.5rem 0;
        color: white !important;
    }
    .hero p {
        font-size: 1.1rem;
        opacity: 0.9;
        margin: 0;
        color: white !important;
    }

    /* Картки */
    .card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(10px);
    }

    /* Статистика */
    .stat-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin-bottom: 1.5rem;
        color: white;
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .stat-number {
        font-size: 2.5rem;
        font-weight: 800;
        line-height: 1;
        color: white;
    }
    .stat-label {
        font-size: 1rem;
        opacity: 0.85;
        color: white;
    }

    /* Елемент детекції */
    .detection-item {
        display: flex;
        align-items: center;
        gap: 1rem;
        padding: 0.6rem 0;
        border-bottom: 1px solid rgba(128,128,128,0.15);
    }
    .detection-name {
        min-width: 100px;
        font-weight: 600;
        font-size: 0.95rem;
    }
    .detection-bar-bg {
        flex: 1;
        height: 8px;
        background: rgba(128,128,128,0.2);
        border-radius: 99px;
        overflow: hidden;
    }
    .detection-bar {
        height: 100%;
        background: linear-gradient(90deg, #667eea, #764ba2);
        border-radius: 99px;
    }
    .detection-pct {
        min-width: 48px;
        text-align: right;
        font-size: 0.9rem;
        font-weight: 600;
        opacity: 0.8;
    }

    /* Кнопка показати більше */
    .show-more {
        color: #667eea;
        cursor: pointer;
        font-size: 0.9rem;
        font-weight: 600;
        text-decoration: none;
        display: inline-flex;
        align-items: center;
        gap: 4px;
        margin-top: 0.75rem;
        background: none;
        border: none;
        padding: 0;
    }

    /* Секція налаштувань */
    .section-label {
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        opacity: 0.5;
        margin-bottom: 0.5rem;
    }

    /* Прибираємо зайві відступи */
    .block-container { padding-top: 1.5rem !important; }
    div[data-testid="stImage"] img { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

# Hero секція
st.markdown("""
<div class="hero">
    <h1>👁️ YOLO Детектор об'єктів</h1>
    <p>Завантажте зображення — YOLOv8 миттєво знайде всі об'єкти на ньому</p>
</div>
""", unsafe_allow_html=True)

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown('<div class="section-label">Налаштування</div>', unsafe_allow_html=True)

    confidence = st.slider(
        "Поріг впевненості",
        min_value=0.1, max_value=0.9,
        value=0.25, step=0.05,
        help="Мінімальна впевненість для відображення об'єкта"
    )
    top_k = st.slider(
        "Топ-N об'єктів у списку",
        min_value=1, max_value=20, value=10
    )

    st.markdown('<div class="section-label" style="margin-top:1rem">Зображення</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Завантажте JPG/PNG",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Оригінал", use_container_width=True)

        if st.button("🔍 Розпізнати", type="primary", use_container_width=True):
            with st.spinner("Виконується детекція..."):
                annotated, detections = predict(model, image, confidence)
            st.session_state["annotated"] = annotated
            st.session_state["detections"] = detections
            st.session_state["show_all"] = False

with col_right:
    if "annotated" in st.session_state:
        st.image(st.session_state["annotated"],
                 caption="Результат детекції",
                 use_container_width=True)

        detections = st.session_state["detections"]
        detections_sorted = sorted(detections, key=lambda x: x[1], reverse=True)

        # Статистика
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-number">{len(detections_sorted)}</div>
            <div class="stat-label">об'єктів знайдено<br>на зображенні</div>
        </div>
        """, unsafe_allow_html=True)

        if "show_all" not in st.session_state:
            st.session_state["show_all"] = False

        items = detections_sorted if st.session_state["show_all"] else detections_sorted[:top_k]
        label = "Всі об'єкти" if st.session_state["show_all"] else f"Топ-{top_k} об'єктів"
        st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)

        # Список детекцій
        rows_html = ""
        for cls_name, conf in items:
            pct = conf * 100
            rows_html += f"""
            <div class="detection-item">
                <div class="detection-name">{cls_name}</div>
                <div class="detection-bar-bg">
                    <div class="detection-bar" style="width:{pct}%"></div>
                </div>
                <div class="detection-pct">{pct:.1f}%</div>
            </div>
            """
        st.markdown(f'<div class="card">{rows_html}</div>', unsafe_allow_html=True)

        if not st.session_state["show_all"] and len(detections_sorted) > top_k:
            if st.button(f"↓ Показати всі ({len(detections_sorted)})"):
                st.session_state["show_all"] = True
                st.rerun()
        elif st.session_state["show_all"]:
            if st.button("↑ Показати менше"):
                st.session_state["show_all"] = False
                st.rerun()
    else:
        st.markdown("""
        <div class="card" style="text-align:center; padding: 4rem 2rem; opacity: 0.5;">
            <div style="font-size: 3rem">👈</div>
            <div style="font-size: 1rem; margin-top: 1rem">
                Завантажте фото і натисніть «Розпізнати»
            </div>
        </div>
        """, unsafe_allow_html=True)
