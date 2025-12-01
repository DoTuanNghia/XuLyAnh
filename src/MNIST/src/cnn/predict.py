# predict.py
import os
import numpy as np
from PIL import Image as PILImage
import matplotlib.pyplot as plt

from model import CNNModel
from input import get_class_mapping

MODEL_DIR = "saved_models"
MODEL_NAME = "mnist_cnn_notebook.npz"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)

# Đường dẫn ảnh cần dự đoán
IMAGE_PATH = "test_digit.png"  # tự thay bằng ảnh của bạn


def preprocess_image(image_path: str, target_size=(28, 28)):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {image_path}")

    img = PILImage.open(image_path).convert("L")  # grayscale
    img = img.resize(target_size, PILImage.LANCZOS)
    img_array = np.array(img, dtype=np.float32) / 255.0
    return img_array


def main():
    print("=== PREDICT MNIST DIGIT ===")

    # 1. Load model
    model, idx_to_class = CNNModel.load_model(MODEL_PATH)
    if model is None:
        print("[ERROR] Không load được model.")
        return

    # 2. Tiền xử lý ảnh
    try:
        img_array = preprocess_image(IMAGE_PATH)
    except Exception as e:
        print("[ERROR] Lỗi xử lý ảnh:", e)
        return

    # 3. Dự đoán
    pred_idx, probs = model.predict(img_array)
    pred_label = idx_to_class.get(pred_idx, str(pred_idx))
    confidence = probs[pred_idx] * 100

    print(f"File: {os.path.basename(IMAGE_PATH)}")
    print(f"→ Dự đoán: {pred_label}")
    print(f"→ Độ tin cậy: {confidence:.2f}%")

    # 4. Hiển thị ảnh
    plt.imshow(img_array, cmap="gray")
    plt.title(f"Predict: {pred_label} ({confidence:.1f}%)")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
