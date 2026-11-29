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
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .block-container { padding-top: 2.5rem !important; max-width: 1080px; }
    div[data-testid="stImage"] img { border-radius: 8px; }

    /* Заголовок */
    .title {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin-bottom: 0.2rem;
    }
    .title span {
        color: #F5C400;
    }
    .subtitle {
        font-size: 0.9rem;
        opacity: 0.4;
        margin-bottom: 2rem;
        font-weight: 400;
    }

    /* Тонкий розділювач */
    .div { height: 1px; background: rgba(128,128,128,0.12); margin: 1.75rem 0; }

    /* Статистика */
    .stat {
        display: inline-flex;
        align-items: baseline;
        gap: 0.4rem;
        margin-bottom: 1rem;
    }
    .stat-n {
        font-size: 2rem;
        font-weight: 800;
        color: #F5C400;
        letter-spacing: -0.04em;
    }
    .stat-l {
        font-size: 0.85rem;
        opacity: 0.45;
    }

    /* Рядок детекції */
    .det {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.5rem 0;
        border-bottom: 1px solid rgba(128,128,128,0.08);
    }
    .det:last-child { border-bottom: none; }
    .det-name {
        min-width: 80px;
        font-size: 0.88rem;
        font-weight: 600;
    }
    .det-track {
        flex: 1;
        height: 4px;
        background: rgba(128,128,128,0.12);
        border-radius: 99px;
        overflow: hidden;
    }
    .det-fill {
        height: 100%;
        background: #F5C400;
        border-radius: 99px;
    }
    .det-pct {
        min-width: 40px;
        text-align: right;
        font-size: 0.82rem;
        opacity: 0.45;
        font-variant-numeric: tabular-nums;
    }

    /* Кнопка показати більше/менше */
    div[data-testid="stButton"] > button[kind="secondary"] {
        background: none !important;
        border: none !important;
        color: #F5C400 !important;
        padding: 0 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        box-shadow: none !important;
    }
    div[data-testid="stButton"] > button[kind="secondary"]:hover {
        opacity: 0.7 !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

# Заголовок
st.markdown('<div class="title">👁 YOLO <span>Детектор</span> об\'єктів</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">YOLOv8n · 80 класів · COCO</div>', unsafe_allow_html=True)

# Налаштування в один рядок
c1, c2 = st.columns(2)
with c1:
    confidence = st.slider("Поріг впевненості", 0.1, 0.9, 0.25, 0.05)
with c2:
    top_k = st.slider("Топ-N об'єктів у списку", 1, 20, 10)

st.markdown('<div class="div"></div>', unsafe_allow_html=True)

# Завантаження файлу
uploaded_file = st.file_uploader(
    "Перетягніть фото або оберіть файл",
    type=["jpg", "jpeg", "png"],
    label_visibility="visible"
)

if uploaded_file:
    file_id = uploaded_file.file_id
    if st.session_state.get("file_id") != file_id:
        st.session_state["file_id"] = file_id
        st.session_state.pop("annotated", None)
        st.session_state.pop("detections", None)
        st.session_state["show_all"] = False
        st.rerun()

    image = Image.open(uploaded_file).convert("RGB")

    if st.button("Розпізнати →", type="primary"):
        with st.spinner(""):
            annotated, detections = predict(model, image, confidence)
        st.session_state["annotated"] = annotated
        st.session_state["detections"] = detections
        st.session_state["show_all"] = False

    st.markdown('<div class="div"></div>', unsafe_allow_html=True)

    # Два фото поруч
    col_l, col_r = st.columns(2, gap="medium")
    with col_l:
        st.caption("Оригінал")
        st.image(image, use_container_width=True)
    with col_r:
        if "annotated" in st.session_state:
            st.caption("Детекція")
            st.image(st.session_state["annotated"], use_container_width=True)
        else:
            st.markdown("""
            <div style="
                aspect-ratio: 4/3;
                border: 1.5px dashed rgba(128,128,128,0.2);
                border-radius: 8px;
                display: flex;
                align-items: center;
                justify-content: center;
                opacity: 0.3;
                font-size: 0.9rem;
            ">натисніть Розпізнати</div>
            """, unsafe_allow_html=True)

    # Результати
    if "detections" in st.session_state:
        st.markdown('<div class="div"></div>', unsafe_allow_html=True)

        detections_sorted = sorted(
            st.session_state["detections"],
            key=lambda x: x[1], reverse=True
        )

        if "show_all" not in st.session_state:
            st.session_state["show_all"] = False

        items = detections_sorted if st.session_state["show_all"] else detections_sorted[:top_k]

        st.markdown(
            f'<div class="stat">'
            f'<span class="stat-n">{len(detections_sorted)}</span>'
            f'<span class="stat-l">об\'єктів знайдено</span>'
            f'</div>',
            unsafe_allow_html=True
        )

        rows = "".join([
            f'<div class="det">'
            f'<div class="det-name">{cls}</div>'
            f'<div class="det-track"><div class="det-fill" style="width:{conf*100:.1f}%"></div></div>'
            f'<div class="det-pct">{conf*100:.0f}%</div>'
            f'</div>'
            for cls, conf in items
        ])
        st.markdown(rows, unsafe_allow_html=True)

        st.markdown("")
        if not st.session_state["show_all"] and len(detections_sorted) > top_k:
            if st.button(f"↓ показати всі ({len(detections_sorted)})", type="secondary"):
                st.session_state["show_all"] = True
                st.rerun()
        elif st.session_state["show_all"]:
            if st.button("↑ показати менше", type="secondary"):
                st.session_state["show_all"] = False
                st.rerun()
