# train.py
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from input import load_mnist_data, get_class_mapping
from model import CNNModel

# Cấu hình
EPOCHS = 5
LEARNING_RATE = 0.01
VAL_SPLIT = 0.1

MODEL_DIR = "saved_models"
MODEL_NAME = "mnist_cnn_notebook.npz"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)


def train_step(model: CNNModel, img: np.ndarray, label: int, lr: float):
    """
    Train 1 sample (SGD)
    """
    # Forward
    probs, _ = model.forward(img, training=True)

    # Cross-entropy loss cho 1 sample
    loss = -np.log(probs[label] + 1e-9)
    acc = 1 if np.argmax(probs) == label else 0

    # Gradient theo logits (softmax + cross-entropy)
    grad_logits = probs.copy()
    grad_logits[label] -= 1.0  # dL/dz = p - y_onehot

    # Backprop ngược qua các layer
    d = model.dense2.backprop(grad_logits, lr)
    d = model.dropout1.backprop(d)
    d = model.relu2.backprop(d)
    d = model.dense1.backprop(d, lr)
    d = model.flatten_layer.backprop(d)
    d = model.pool1.backprop(d)
    d = model.relu1.backprop(d)
    model.conv1.backprop(d, lr)

    return float(loss), int(acc)


def evaluate(model: CNNModel, images: np.ndarray, labels: np.ndarray):
    """
    Đánh giá model trên tập validation/test.
    """
    total_loss = 0.0
    correct = 0
    n = len(images)

    for img, lbl in zip(images, labels):
        probs, _ = model.forward(img, training=False)
        total_loss += -np.log(probs[lbl] + 1e-9)
        if np.argmax(probs) == lbl:
            correct += 1

    return total_loss / n, (correct / n) * 100.0


def plot_history(history, save_dir=MODEL_DIR):
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train vs Val Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history["train_acc"], label="Train Acc")
    plt.plot(history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Train vs Val Accuracy")
    plt.legend()
    plt.grid(True)

    chart_path = os.path.join(save_dir, "training_history.png")
    plt.savefig(chart_path)
    print(f"[INFO] Đã lưu biểu đồ training: {chart_path}")


def main():
    print("=== TRAIN CNN MNIST (NumPy + Keras data) ===")

    # 1. Load dữ liệu MNIST
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_mnist_data(val_split=VAL_SPLIT)
    idx_to_class, _ = get_class_mapping(num_classes=10)

    print(f"[INFO] Train: {x_train.shape}, Val: {x_val.shape}, Test: {x_test.shape}")

    # 2. Khởi tạo model
    model = CNNModel(input_shape=(28, 28), num_classes=10)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    # 3. Vòng lặp training
    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()

        # Shuffle train set mỗi epoch
        perm = np.random.permutation(len(x_train))
        x_train_shuffled = x_train[perm]
        y_train_shuffled = y_train[perm]

        epoch_loss = 0.0
        epoch_acc = 0

        for i, (img, lbl) in enumerate(zip(x_train_shuffled, y_train_shuffled)):
            loss, acc = train_step(model, img, int(lbl), LEARNING_RATE)
            epoch_loss += loss
            epoch_acc += acc

            if i % 1000 == 0:
                percent = (i / len(x_train_shuffled)) * 100
                print(f"\r[Epoch {epoch}] ... {percent:.1f}% ", end="")

        train_loss = epoch_loss / len(x_train_shuffled)
        train_acc = (epoch_acc / len(x_train_shuffled)) * 100.0

        # Đánh giá trên tập validation
        val_loss, val_acc = evaluate(model, x_val, y_val)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - start_time
        print(
            f"\rEpoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
            f"Time: {elapsed:.1f}s"
        )

    # 4. Lưu model và plot
    print("[INFO] Đang lưu model...")
    model.save_model(MODEL_PATH, idx_to_class)
    plot_history(history, save_dir=MODEL_DIR)

    # 5. Đánh giá cuối cùng trên test set
    test_loss, test_acc = evaluate(model, x_test, y_test)
    print(f"[TEST] Loss: {test_loss:.4f} | Acc: {test_acc:.2f}%")

    print("=== DONE ===")


if __name__ == "__main__":
    main()
