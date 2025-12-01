# model.py
import numpy as np
import os
from layers import Conv, ReLU, MaxPool, Flatten, Dense, Dropout, Softmax


class CNNModel:
    """
    CNN đơn giản cho MNIST (28x28, 10 lớp).
    
    Kiến trúc:
        Conv(8 filters, 3x3) → ReLU → MaxPool(2x2)
        → Flatten
        → Dense(128) → ReLU → Dropout(0.5)
        → Dense(10) → Softmax
    """

    def __init__(
        self,
        input_shape=(28, 28),
        num_classes: int = 10,
        conv_filters: int = 8,
        conv_kernel_size: int = 3,
        pool_size: int = 2,
        pool_stride: int = 2,
        dense1_nodes: int = 128,
        dropout_rate: float = 0.5
    ):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.conv_filters = conv_filters
        self.conv_kernel_size = conv_kernel_size
        self.pool_size = pool_size
        self.pool_stride = pool_stride
        self.dense1_nodes = dense1_nodes
        self.dropout_rate = dropout_rate

        # Layer convolution
        self.conv1 = Conv(num_filters=self.conv_filters, filter_size=self.conv_kernel_size)
        self.relu1 = ReLU()
        self.pool1 = MaxPool(pool_size=self.pool_size, stride=self.pool_stride)
        self.flatten_layer = Flatten()

        # Tính kích thước sau Conv + Pool
        conv_out_h = self.input_shape[0] - self.conv_kernel_size + 1
        conv_out_w = self.input_shape[1] - self.conv_kernel_size + 1
        pool_out_h = (conv_out_h - self.pool_size) // self.pool_stride + 1
        pool_out_w = (conv_out_w - self.pool_size) // self.pool_stride + 1
        self.flattened_size = pool_out_h * pool_out_w * self.conv_filters

        # Fully connected layers
        self.dense1 = Dense(input_len=self.flattened_size, output_len=self.dense1_nodes)
        self.relu2 = ReLU()
        self.dropout1 = Dropout(rate=self.dropout_rate)
        self.dense2 = Dense(input_len=self.dense1_nodes, output_len=self.num_classes)
        self.softmax = Softmax()

        print("[INFO] CNNModel initialized")
        print(f"  - Input shape     : {self.input_shape}")
        print(f"  - Flattened size  : {self.flattened_size}")
        print(f"  - Num classes     : {self.num_classes}")
        print(f"  - Total parameters: ~{self._count_parameters():,}")

    def _count_parameters(self) -> int:
        conv_params = self.conv_filters * self.conv_kernel_size * self.conv_kernel_size
        dense1_params = self.flattened_size * self.dense1_nodes + self.dense1_nodes
        dense2_params = self.dense1_nodes * self.num_classes + self.num_classes
        return conv_params + dense1_params + dense2_params

    def forward(self, image: np.ndarray, training: bool = True):
        """
        Chạy forward cho 1 ảnh MNIST (28x28).
        image: numpy 2D (28,28), giá trị [0,1]
        """
        # Đưa về [-0.5, 0.5] để ổn định hơn
        x = image - 0.5

        x = self.conv1.forward(x)
        x = self.relu1.forward(x)
        x = self.pool1.forward(x)
        x = self.flatten_layer.forward(x)
        x = self.dense1.forward(x)
        x = self.relu2.forward(x)
        x = self.dropout1.forward(x, training=training)
        logits = self.dense2.forward(x)
        probs = self.softmax.forward(logits)

        return probs, logits

    def predict(self, image: np.ndarray):
        """
        Dự đoán class cho 1 ảnh.
        """
        probs, _ = self.forward(image, training=False)
        pred_idx = int(np.argmax(probs))
        return pred_idx, probs

    def save_model(self, path: str, idx_to_class_map: dict) -> bool:
        print(f"[INFO] Saving model to {path}...")
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            data = {
                # Architecture
                "img_h": self.input_shape[0],
                "img_w": self.input_shape[1],
                "num_classes": self.num_classes,
                "conv_filters": self.conv_filters,
                "conv_kernel_size": self.conv_kernel_size,
                "pool_size": self.pool_size,
                "pool_stride": self.pool_stride,
                "dense1_nodes": self.dense1_nodes,
                "dropout_rate": self.dropout_rate,
                # Params
                "conv1_filters": self.conv1.filters,
                "dense1_weights": self.dense1.weights,
                "dense1_biases": self.dense1.biases,
                "dense2_weights": self.dense2.weights,
                "dense2_biases": self.dense2.biases,
                # Class mapping
                "idx_to_class_map": np.array(list(idx_to_class_map.items()), dtype=object),
            }
            np.savez(path, **data)
            print("[SUCCESS] Model saved.")
            return True
        except Exception as e:
            print("[ERROR] Lỗi khi lưu model:", e)
            return False

    @staticmethod
    def load_model(path: str):
        print(f"[INFO] Loading model from {path}...")
        if not os.path.exists(path):
            print("[ERROR] File không tồn tại.")
            return None, None

        try:
            data = np.load(path, allow_pickle=True)
            model = CNNModel(
                input_shape=(int(data["img_h"]), int(data["img_w"])),
                num_classes=int(data["num_classes"]),
                conv_filters=int(data["conv_filters"]),
                conv_kernel_size=int(data["conv_kernel_size"]),
                pool_size=int(data["pool_size"]),
                pool_stride=int(data["pool_stride"]),
                dense1_nodes=int(data["dense1_nodes"]),
                dropout_rate=float(data["dropout_rate"]),
            )

            model.conv1.filters = data["conv1_filters"]
            model.dense1.weights = data["dense1_weights"]
            model.dense1.biases = data["dense1_biases"]
            model.dense2.weights = data["dense2_weights"]
            model.dense2.biases = data["dense2_biases"]

            idx_to_class_map = {int(k): v for k, v in data["idx_to_class_map"]}

            print("[SUCCESS] Model loaded.")
            return model, idx_to_class_map
        except Exception as e:
            print("[ERROR] Lỗi khi load model:", e)
            return None, None
