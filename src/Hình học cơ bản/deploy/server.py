import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models, activations
from flask import Flask, request, jsonify, render_template

# ===========================================================
# 1. ĐỊNH NGHĨA LẠI CUSTOM LAYERS (Vẫn cần để dựng khung)
# ===========================================================
class MyConv2D(layers.Layer):
    def __init__(self, filters, kernel_size, padding='SAME', activation=None, **kwargs):
        super(MyConv2D, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.padding = padding
        self.activation = activations.get(activation)
    def build(self, input_shape):
        self.w = self.add_weight(shape=(self.kernel_size[0], self.kernel_size[1], input_shape[-1], self.filters), initializer='glorot_uniform', trainable=True, name='kernel')
        self.b = self.add_weight(shape=(self.filters,), initializer='zeros', trainable=True, name='bias')
    def call(self, inputs):
        x = tf.nn.conv2d(inputs, self.w, strides=[1, 1, 1, 1], padding=self.padding)
        x = tf.nn.bias_add(x, self.b)
        if self.activation: x = self.activation(x)
        return x

class MyMaxPooling2D(layers.Layer):
    def __init__(self, pool_size=(2, 2), strides=(2, 2), **kwargs):
        super(MyMaxPooling2D, self).__init__(**kwargs)
        self.pool_size = pool_size
        self.strides = strides
    def call(self, inputs):
        return tf.nn.max_pool2d(inputs, ksize=[1, self.pool_size[0], self.pool_size[1], 1], strides=[1, self.strides[0], self.strides[1], 1], padding='VALID')

class MyFlatten(layers.Layer):
    def __init__(self, **kwargs): super(MyFlatten, self).__init__(**kwargs)
    def call(self, inputs):
        flatten_size = 1
        for d in inputs.shape[1:]: flatten_size *= d
        return tf.reshape(inputs, [-1, flatten_size])

class MyDense(layers.Layer):
    def __init__(self, units, activation=None, **kwargs):
        super(MyDense, self).__init__(**kwargs)
        self.units = units
        self.activation = activations.get(activation)
    def build(self, input_shape):
        self.w = self.add_weight(shape=(input_shape[-1], self.units), initializer='glorot_uniform', trainable=True, name='weights')
        self.b = self.add_weight(shape=(self.units,), initializer='zeros', trainable=True, name='bias')
    def call(self, inputs):
        x = tf.matmul(inputs, self.w) + self.b
        if self.activation: x = self.activation(x)
        return x

class MyDropout(layers.Layer):
    def __init__(self, rate, **kwargs):
        super(MyDropout, self).__init__(**kwargs)
        self.rate = rate
    def call(self, inputs, training=None):
        if training: return tf.nn.dropout(inputs, rate=self.rate)
        return inputs

# ===========================================================
# 2. HÀM DỰNG KHUNG MODEL (Kiến trúc y hệt lúc train)
# ===========================================================
def build_model():
    # Định nghĩa lại cấu trúc Sequential mà bạn đã train
    model = models.Sequential([
        layers.Input(shape=(64, 64, 3)),
        
        MyConv2D(filters=32, kernel_size=(3,3), activation='relu'),
        MyMaxPooling2D(pool_size=(2,2)),

        MyConv2D(filters=64, kernel_size=(3,3), activation='relu'),
        MyMaxPooling2D(pool_size=(2,2)),

        MyConv2D(filters=128, kernel_size=(3,3), activation='relu'),
        MyMaxPooling2D(pool_size=(2,2)),

        MyFlatten(),
        MyDense(units=128, activation='relu'),
        MyDropout(rate=0.5),
        
        # Output 3 lớp (Circle, Square, Triangle)
        MyDense(units=3, activation='softmax')
    ])
    return model

# ===========================================================
# 3. KHỞI TẠO FLASK & NẠP TRỌNG SỐ
# ===========================================================
app = Flask(__name__)

# Tên file trọng số của bạn
WEIGHTS_FILE = 'my_model_weights.weights.h5'
CLASS_NAMES = ['Circle', 'Square', 'Triangle'] # Nhớ đúng thứ tự 0, 1, 2

print("⏳ Đang khởi tạo model và nạp trọng số...")
try:
    # B1: Dựng khung
    model = build_model()
    # B2: Nạp trọng số
    model.load_weights(WEIGHTS_FILE)
    print(f"✅ Đã nạp trọng số từ '{WEIGHTS_FILE}' thành công!")
except Exception as e:
    print(f"❌ Lỗi nạp trọng số: {e}")

# --- ROUTE GIAO DIỆN ---
@app.route('/')
def index():
    return render_template('index.html')

# --- ROUTE DỰ ĐOÁN ---
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Không có file ảnh'}), 400
    
    file = request.files['file']
    
    try:
        img = Image.open(file).convert('RGB')
        img = img.resize((64, 64))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Dự đoán
        prediction = model.predict(img_array)
        
        pred_idx = np.argmax(prediction)
        result = CLASS_NAMES[pred_idx]
        confidence = float(np.max(prediction)) * 100
        
        return jsonify({
            'result': result,
            'confidence': f"{confidence:.2f}%"
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)