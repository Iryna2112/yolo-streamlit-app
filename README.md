# yolo-streamlit-app
# 🎯 YOLOv8 — Детектор об'єктів

Веб-додаток для детекції об'єктів на зображеннях за допомогою YOLOv8.

## 🔗 Посилання
[Відкрити додаток](https://your-app-name.streamlit.app) ← замінити після розгортання

## 🤖 Модель
- **YOLOv8n** (nano) — легка та швидка версія YOLOv8
- Навчена на датасеті **COCO** (80 класів)
- Бібліотека: [Ultralytics](https://ultralytics.com)

## 📦 80 класів які розпізнає модель
людина, велосипед, автомобіль, мотоцикл, літак, автобус, потяг, вантажівка, човен,
світлофор, кіт, собака, кінь, вівця, корова, слон, ведмідь, зебра, жираф,
рюкзак, парасолька, сумка, краватка, валіза, м'яч, повітряний змій, пляшка,
келих, чашка, ніж, ложка, миска, банан, яблуко, бутерброд, піца, стілець,
диван, рослина, ноутбук, телефон, пульт, клавіатура, мікрохвильовка та інші.

## ✨ Функції
- 📸 Завантаження JPG/PNG зображень
- 🎚️ Регулювання порогу впевненості
- 🔢 Вибір кількості об'єктів для відображення
- 📊 Шкала впевненості для кожного об'єкта

## 🚀 Локальний запуск

```bash
# 1. Клонувати репозиторій
git clone https://github.com/твій-юзернейм/yolo-streamlit-app.git
cd yolo-streamlit-app

# 2. Створити віртуальне середовище
python -m venv venv

# 3. Активувати середовище
venv\Scripts\activate          # Windows (cmd)
source venv/Scripts/activate   # Windows (Git Bash)
source venv/bin/activate       # macOS / Linux

# 4. Встановити залежності
pip install -r requirements.txt

# 5. Запустити додаток
streamlit run app.py
```

Додаток відкриється автоматично на http://localhost:8501

## 🛠️ Технології
- [Streamlit](https://streamlit.io)
- [Ultralytics YOLOv8](https://ultralytics.com)
- [Pillow](https://pillow.readthedocs.io)

