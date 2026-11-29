import streamlit as st
from PIL import Image
from model import load_model, predict

st.set_page_config(page_title="YOLO Детектор об'єктів", page_icon="👁️", layout="wide")

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

st.title("YOLOv8 — Детекція об'єктів")
st.write("Завантажте зображення і модель знайде всі об'єкти на ньому")

col_left, col_right = st.columns([1, 1])

with col_left:
    confidence = st.slider(
        "Поріг впевненості",
        min_value=0.1,
        max_value=0.9,
        value=0.25,
        step=0.05,
        help="Мінімальна впевненість для відображення об'єкта"
    )

    top_k = st.slider(
        "Показати топ-N об'єктів",
        min_value=1,
        max_value=20,
        value=10
    )

    uploaded_file = st.file_uploader(
        "Завантажте JPG/PNG",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Оригінал", use_container_width=True)

        if st.button("Розпізнати", type="primary"):
            with st.spinner("Виконується детекція..."):
                annotated, detections = predict(model, image, confidence)
            st.session_state["annotated"] = annotated
            st.session_state["detections"] = detections
            st.session_state["show_all"] = False

with col_right:
    if "annotated" in st.session_state:
        st.image(st.session_state["annotated"], caption="Результат детекції",
