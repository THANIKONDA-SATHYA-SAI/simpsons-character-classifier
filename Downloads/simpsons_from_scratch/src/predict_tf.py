"""
predict_tf.py — Run inference on unseen Simpsons images using the exported TF model.
Saves results as a CSV: image_path, predicted_class.
"""

import os
import json
import csv
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image

# === CONFIG ===
MODEL_PATH = "exports/simpsons_model_tf.keras"   # or use "exports/best_tf_model.h5"
LABEL_MAP_PATH = "exports/label_map.json"
UNSEEN_DIR = "data/unseen"
OUTPUT_CSV = "exports/predictions_tf.csv"

IMG_SIZE = (224, 224)

# === LOAD MODEL ===
print("🔹 Loading trained TensorFlow model...")
model = keras.models.load_model(MODEL_PATH)

# === LOAD LABEL MAP ===
print("🔹 Loading label map...")
with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)
idx_to_label = {int(k): v for k, v in label_map.items()}

# === LOAD IMAGES ===
print("🔹 Scanning unseen images...")
image_paths = []
for root, _, files in os.walk(UNSEEN_DIR):
    for file in files:
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            image_paths.append(os.path.join(root, file))

if not image_paths:
    print("⚠️ No images found in data/unseen/. Exiting.")
    exit()

print(f"Found {len(image_paths)} unseen images.")

# === PREPROCESS & PREDICT ===
results = []
for img_path in image_paths:
    img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr, verbose=0)
    pred_idx = int(np.argmax(preds))
    pred_label = idx_to_label[pred_idx]

    results.append((img_path, pred_label))

# === SAVE RESULTS ===
print(f"💾 Writing predictions to {OUTPUT_CSV}")
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "predicted_class"])
    writer.writerows(results)

print(f"✅ Done! Wrote {len(results)} predictions to {OUTPUT_CSV}")

