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
    .block-container { padding-top: 2rem !important; max-width: 1100px; }
    div[data-testid="stImage"] img { border-radius: 10px; }

    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .hero-sub {
        font-size: 0.95rem;
        opacity: 0.5;
        margin-bottom: 1.5rem;
    }
    .divider {
        height: 1px;
        background: rgba(128,128,128,0.15);
        margin: 1.5rem 0;
    }
    .stat-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border-radius: 99px;
        padding: 0.4rem 1rem;
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: 1rem;
    }
    .det-row {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.45rem 0;
        border-bottom: 1px solid rgba(128,128,128,0.1);
    }
    .det-name {
        min-width: 90px;
        font-size: 0.9rem;
        font-weight: 600;
    }
    .det-track {
        flex: 1;
        height: 6px;
        background: rgba(128,128,128,0.15);
        border-radius: 99px;
        overflow: hidden;
    }
    .det-fill {
        height: 100%;
        background: linear-gradient(90deg, #667eea, #764ba2);
        border-radius: 99px;
    }
    .det-pct {
        min-width: 42px;
        text-align: right;
        font-size: 0.85rem;
        opacity: 0.6;
    }
    .settings-row {
        display: flex;
        gap: 2rem;
        align-items: flex-start;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

st.markdown('<div class="hero-title">👁️ YOLO Детектор об\'єктів</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Завантажте зображення — YOLOv8 миттєво знайде всі об\'єкти</div>', unsafe_allow_html=True)

# Налаштування в один рядок
c1, c2, c3 = st.columns([1, 1, 2])
with c1:
    confidence = st.slider("Поріг впевненості", 0.1, 0.9, 0.25, 0.05)
with c2:
    top_k = st.slider("Топ-N об'єктів", 1, 20, 10)
with c3:
    uploaded_file = st.file_uploader(
        "Завантажте JPG/PNG",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    if st.button("🔍  Розпізнати", type="primary"):
        with st.spinner("Детекція..."):
            annotated, detections = predict(model, image, confidence)
        st.session_state["annotated"] = annotated
        st.session_state["detections"] = detections
        st.session_state["show_all"] = False

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    if "annotated" in st.session_state:
        # Два фото поруч
        col_orig, col_det = st.columns(2, gap="medium")
        with col_orig:
            st.caption("Оригінал")
            st.image(image, use_container_width=True)
        with col_det:
            st.caption("Результат детекції")
            st.image(st.session_state["annotated"], use_container_width=True)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        # Список детекцій
        detections = st.session_state["detections"]
        detections_sorted = sorted(detections, key=lambda x: x[1], reverse=True)

        st.markdown(
            f'<div class="stat-pill">🎯 {len(detections_sorted)} об\'єктів знайдено</div>',
            unsafe_allow_html=True
        )

        if "show_all" not in st.session_state:
            st.session_state["show_all"] = False

        items = detections_sorted if st.session_state["show_all"] else detections_sorted[:top_k]
        label = "Всі об'єкти" if st.session_state["show_all"] else f"Топ-{top_k}"
        st.caption(label)

        rows_html = "".join([
            f'<div class="det-row">'
            f'<div class="det-name">{cls}</div>'
            f'<div class="det-track"><div class="det-fill" style="width:{conf*100:.1f}%"></div></div>'
            f'<div class="det-pct">{conf*100:.1f}%</div>'
            f'</div>'
            for cls, conf in items
        ])
        st.markdown(rows_html, unsafe_allow_html=True)

        st.markdown("")
        if not st.session_state["show_all"] and len(detections_sorted) > top_k:
            if st.button(f"↓ Показати всі ({len(detections_sorted)})"):
                st.session_state["show_all"] = True
                st.rerun()
        elif st.session_state["show_all"]:
            if st.button("↑ Показати менше"):
                st.session_state["show_all"] = False
                st.rerun()
    else:
        col_orig, col_det = st.columns(2, gap="medium")
        with col_orig:
            st.caption("Оригінал")
            st.image(image, use_container_width=True)
        with col_det:
            st.markdown("""
            <div style="
                height: 100%;
                min-height: 200px;
                border: 2px dashed rgba(128,128,128,0.2);
                border-radius: 10px;
                display: flex;
                align-items: center;
                justify-content: center;
                flex-direction: column;
                gap: 0.5rem;
                opacity: 0.4;
                padding: 2rem;
                text-align: center;
            ">
                <div style="font-size:2rem">🔍</div>
                <div>Натисніть «Розпізнати»</div>
            </div>
            """, unsafe_allow_html=True)
