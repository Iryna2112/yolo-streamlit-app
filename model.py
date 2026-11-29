from ultralytics import YOLO
from PIL import Image
import numpy as np

def load_model():
    """Завантажує YOLOv8n — відбувається один раз завдяки кешуванню."""
    return YOLO("yolov8n.pt")


def predict(model, image: Image.Image, confidence: float = 0.25):
    """
    Запускає детекцію об'єктів на зображенні.
    Повертає: зображення з рамками, список знайдених об'єктів.
    """
    results = model(image, conf=confidence)[0]

    # Зображення з намальованими рамками
    annotated = Image.fromarray(results.plot())

    # Список знайдених об'єктів: (назва класу, впевненість)
    detections = []
    for box in results.boxes:
        cls_name = model.names[int(box.cls)]
        conf = float(box.conf)
        detections.append((cls_name, conf))

    return annotated, detections
