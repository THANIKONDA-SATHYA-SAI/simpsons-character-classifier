import sys
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image

# ----------------------------------------
# ✅ AUTO-DETECT PROJECT ROOT (VERY IMPORTANT)
# ----------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "exports", "simpsons_super_tf.keras")
CLASS_DIR = os.path.join(BASE_DIR, "data", "simpsons-dataset")

IMAGE_SIZE = (256, 256)

# ----------------------------------------
# ✅ VERIFY DATASET EXISTS
# ----------------------------------------
if not os.path.exists(CLASS_DIR):
    print("❌ Dataset folder not found at:")
    print(CLASS_DIR)
    sys.exit(1)

# ----------------------------------------
# ✅ LOAD CLASSES
# ----------------------------------------
class_names = sorted([
    d.name for d in os.scandir(CLASS_DIR)
    if d.is_dir() and not d.name.startswith(".")
])

print(f"✅ Loaded classes: {len(class_names)}")

# ----------------------------------------
# ✅ LOAD MODEL
# ----------------------------------------
print(f"🔹 Loading model from: {MODEL_PATH}")
model = keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# ----------------------------------------
# ✅ LOAD IMAGE
# ----------------------------------------
if len(sys.argv) < 2:
    print("❌ Please provide an image path")
    print("✅ Example:")
    print("python src/predict_single.py data/simpsons-dataset/marge_simpson/00928132.jpg")
    sys.exit(1)

IMAGE_PATH = sys.argv[1]

if not os.path.exists(IMAGE_PATH):
    print(f"❌ Image not found: {IMAGE_PATH}")
    sys.exit(1)

img = image.load_img(IMAGE_PATH, target_size=IMAGE_SIZE)
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# ----------------------------------------
# ✅ PREDICT
# ----------------------------------------
pred = model.predict(img_array)
pred_index = np.argmax(pred)
confidence = np.max(pred)

print("\n🔮 **PREDICTION RESULT**")
print("--------------------------")
print(f"📌 File: {IMAGE_PATH}")
print(f"🟡 Predicted Class: {class_names[pred_index]}")
print(f"🔢 Confidence: {confidence:.4f}")
