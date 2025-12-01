# layers.py
import numpy as np


class Conv:
    """
    Convolutional Layer 2D (single-channel) – dùng cho MNIST (ảnh grayscale).
    """
    def __init__(self, num_filters: int, filter_size: int = 3):
        self.num_filters = num_filters
        self.filter_size = filter_size
        # Khởi tạo filters với phân phối chuẩn, scale nhẹ để ổn định gradient
        self.filters = np.random.randn(num_filters, filter_size, filter_size) / (filter_size * filter_size)
        self.padding = 0
        self.last_input = None

    def iterate_regions(self, image):
        """
        Duyệt qua từng vùng con của ảnh với kích thước filter.
        image: 2D (H, W)
        """
        h, w = image.shape
        for i in range(h - self.filter_size + 1):
            for j in range(w - self.filter_size + 1):
                im_region = image[i:i + self.filter_size, j:j + self.filter_size]
                yield im_region, i, j

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        input_data: ảnh 2D (H, W)
        output: feature map 3D (H', W', num_filters)
        """
        self.last_input = input_data
        h, w = input_data.shape
        out_h = h - self.filter_size + 1
        out_w = w - self.filter_size + 1

        output = np.zeros((out_h, out_w, self.num_filters))

        for im_region, i, j in self.iterate_regions(input_data):
            # im_region shape: (filter_size, filter_size)
            # filters shape: (num_filters, filter_size, filter_size)
            # kết quả: vector (num_filters,)
            output[i, j] = np.sum(im_region * self.filters, axis=(1, 2))

        return output

    def backprop(self, d_l_d_out: np.ndarray, learn_rate: float):
        """
        d_l_d_out: gradient từ layer sau, shape (H', W', num_filters)
        Cập nhật filters, không trả gradient về trước vì đây là layer đầu.
        """
        d_l_d_filters = np.zeros(self.filters.shape)

        for im_region, i, j in self.iterate_regions(self.last_input):
            for f in range(self.num_filters):
                d_l_d_filters[f] += d_l_d_out[i, j, f] * im_region

        self.filters -= learn_rate * d_l_d_filters
        # Không trả gradient về input (nếu cần thì có thể implement thêm)
        return None


class ReLU:
    """
    ReLU activation: max(0, x)
    """
    def __init__(self):
        self.last_input = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        self.last_input = input_data
        return np.maximum(0, input_data)

    def backprop(self, d_l_d_out: np.ndarray) -> np.ndarray:
        relu_grad = (self.last_input > 0)
        return d_l_d_out * relu_grad


class MaxPool:
    """
    Max Pooling 2D – dùng để giảm kích thước không gian.
    """
    def __init__(self, pool_size: int = 2, stride: int = 2):
        self.pool_size = pool_size
        self.stride = stride
        self.last_input = None

    def iterate_regions(self, image: np.ndarray):
        """
        image: 3D (H, W, C)
        """
        h, w, _ = image.shape
        new_h = (h - self.pool_size) // self.stride + 1
        new_w = (w - self.pool_size) // self.stride + 1

        for i in range(new_h):
            for j in range(new_w):
                im_region = image[
                    i * self.stride:i * self.stride + self.pool_size,
                    j * self.stride:j * self.stride + self.pool_size
                ]
                yield im_region, i, j

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        self.last_input = input_data
        h, w, c = input_data.shape

        out_h = (h - self.pool_size) // self.stride + 1
        out_w = (w - self.pool_size) // self.stride + 1
        output = np.zeros((out_h, out_w, c))

        for im_region, i, j in self.iterate_regions(input_data):
            output[i, j] = np.max(im_region, axis=(0, 1))

        return output

    def backprop(self, d_l_d_out: np.ndarray) -> np.ndarray:
        d_l_d_input = np.zeros_like(self.last_input)

        for im_region, i, j in self.iterate_regions(self.last_input):
            h_r, w_r, c = im_region.shape
            max_vals = np.max(im_region, axis=(0, 1))

            for h_i in range(h_r):
                for w_i in range(w_r):
                    for ch in range(c):
                        if im_region[h_i, w_i, ch] == max_vals[ch]:
                            h_idx = i * self.stride + h_i
                            w_idx = j * self.stride + w_i
                            d_l_d_input[h_idx, w_idx, ch] += d_l_d_out[i, j, ch]

        return d_l_d_input


class Flatten:
    """
    Flatten tensor nhiều chiều → vector 1D.
    """
    def __init__(self):
        self.last_input_shape = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        self.last_input_shape = input_data.shape
        return input_data.flatten()

    def backprop(self, d_l_d_out: np.ndarray) -> np.ndarray:
        return d_l_d_out.reshape(self.last_input_shape)


class Dense:
    """
    Fully Connected Layer: y = Wx + b
    """
    def __init__(self, input_len: int, output_len: int):
        self.weights = np.random.randn(input_len, output_len) / np.sqrt(input_len)
        self.biases = np.zeros(output_len)
        self.last_input = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        self.last_input = input_data
        return np.dot(input_data, self.weights) + self.biases

    def backprop(self, d_l_d_out: np.ndarray, learn_rate: float) -> np.ndarray:
        d_l_d_weights = np.outer(self.last_input, d_l_d_out)
        d_l_d_biases = d_l_d_out
        d_l_d_input = np.dot(d_l_d_out, self.weights.T)

        self.weights -= learn_rate * d_l_d_weights
        self.biases -= learn_rate * d_l_d_biases

        return d_l_d_input


class Dropout:
    """
    Dropout – tắt ngẫu nhiên một phần neuron trong lúc train.
    """
    def __init__(self, rate: float):
        if not 0.0 <= rate < 1.0:
            raise ValueError("Dropout rate phải trong [0,1)")
        self.rate = rate
        self.mask = None

    def forward(self, input_data: np.ndarray, training: bool = True) -> np.ndarray:
        if not training or self.rate == 0.0:
            return input_data
        self.mask = (np.random.rand(*input_data.shape) > self.rate) / (1.0 - self.rate)
        return input_data * self.mask

    def backprop(self, d_l_d_out: np.ndarray) -> np.ndarray:
        if self.mask is None:
            return d_l_d_out
        return d_l_d_out * self.mask


class Softmax:
    """
    Softmax – chuyển logits → xác suất.
    """
    def __init__(self):
        self.last_logits = None
        self.last_probs = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        self.last_logits = input_data
        shifted = input_data - np.max(input_data)
        exp_vals = np.exp(shifted)
        probs = exp_vals / np.sum(exp_vals)
        self.last_probs = probs
        return probs

    def backprop(self, d_l_d_out_probs: np.ndarray) -> np.ndarray:
        """
        dL/dz_k = p_k * (dL/dp_k - sum_i dL/dp_i * p_i)
        """
        p = self.last_probs
        return p * (d_l_d_out_probs - np.sum(d_l_d_out_probs * p))
