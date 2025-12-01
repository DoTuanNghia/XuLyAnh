import base64
import io
import os           # <== thêm
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template

from model import CNNModel
from input import get_class_mapping

# ==== Đường dẫn model tuyệt đối theo vị trí app.py ====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "mnist_cnn_notebook.npz")

app = Flask(__name__)

# ===== 1. Load model =====
model, idx_to_class = CNNModel.load_model(MODEL_PATH)

# Nếu load fail thì dừng hẳn app, báo lỗi rõ ràng
if model is None:
    raise RuntimeError(f"Không load được model từ {MODEL_PATH}. Kiểm tra lại file .npz hoặc train.py.")

# ===== 2. Tiền xử lý VN — UPLOAD & DRAW =====
def preprocess(img: Image.Image):
    img = img.convert("L")          # grayscale
    img = img.resize((28, 28))
    img = np.array(img).astype("float32") / 255.0

    # đảo màu vì MNIST là nền đen – chữ trắng
    img = 1.0 - img

    return img


# ===== 3. API: predict from canvas =====
@app.post("/api/predict_canvas")
def predict_canvas():
    data = request.json["image"]
    img_bytes = base64.b64decode(data.split(",")[1])
    img = Image.open(io.BytesIO(img_bytes))

    img_array = preprocess(img)
    pred_idx, probs = model.predict(img_array)
    label = idx_to_class[pred_idx]

    return jsonify({
        "label": label,
        "confidence": float(probs[pred_idx])
    })


# ===== 4. API: predict from upload =====
@app.post("/api/predict_upload")
def predict_upload():
    file = request.files["file"]
    img = Image.open(file.stream)

    img_array = preprocess(img)
    pred_idx, probs = model.predict(img_array)
    label = idx_to_class[pred_idx]

    return jsonify({
        "label": label,
        "confidence": float(probs[pred_idx])
    })


# ===== 5. Trang web =====
@app.get("/")
def home():
    return render_template("index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
