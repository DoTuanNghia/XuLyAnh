# input.py
import numpy as np
from typing import Tuple
import tensorflow as tf
from keras.datasets import mnist


def load_mnist_data(
    val_split: float = 0.1,
    shuffle: bool = True,
    random_seed: int = 42
):
    """
    Load dữ liệu MNIST bằng Keras, chuẩn hóa và tách train/val/test.
    
    Trả về:
        (x_train, y_train): training set sau khi tách validation
        (x_val, y_val): validation set
        (x_test, y_test): test set gốc của MNIST
    Tất cả ảnh có shape (28, 28), dtype float32, giá trị trong [0, 1].
    """

    if not 0.0 < val_split < 1.0:
        raise ValueError(f"val_split phải nằm trong (0,1), hiện tại = {val_split}")

    print("[INFO] Đang load MNIST từ Keras...")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # x_train: (60000, 28, 28), x_test: (10000, 28, 28)
    print(f"[INFO] Train shape: {x_train.shape}, Test shape: {x_test.shape}")

    # Chuẩn hóa về [0,1]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Tách train/val từ x_train
    num_train = x_train.shape[0]
    num_val = int(num_train * val_split)

    if shuffle:
        np.random.seed(random_seed)
        indices = np.random.permutation(num_train)
        x_train = x_train[indices]
        y_train = y_train[indices]

    x_val = x_train[:num_val]
    y_val = y_train[:num_val]

    x_train_final = x_train[num_val:]
    y_train_final = y_train[num_val:]

    print("[INFO] Sau khi tách validation:")
    print(f"  - Train: {x_train_final.shape[0]} mẫu")
    print(f"  - Val  : {x_val.shape[0]} mẫu")
    print(f"  - Test : {x_test.shape[0]} mẫu")

    return (x_train_final, y_train_final), (x_val, y_val), (x_test, y_test)


def get_class_mapping(num_classes: int = 10):
    """
    Trả về mapping index -> class name cho MNIST (0-9).
    """
    idx_to_class = {i: str(i) for i in range(num_classes)}
    class_to_idx = {v: k for k, v in idx_to_class.items()}
    return idx_to_class, class_to_idx


if __name__ == "__main__":
    # Test nhanh
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_mnist_data()
    print("Ví dụ nhãn đầu tiên train:", y_train[0])
