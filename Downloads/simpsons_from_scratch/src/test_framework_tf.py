import os
import sys
import numpy as np
from tensorflow import keras
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# ------------------------------
# 1) Read model path from argv
# ------------------------------
if len(sys.argv) > 1:
    MODEL_PATH = sys.argv[1]
else:
    MODEL_PATH = "exports/simpsons_model_tf.keras"  # default

DATA_DIR  = "data/simpsons-dataset"
IMAGE_SIZE = (256, 256)
BATCH_SIZE = 32

print(f"🔹 Loading model from {MODEL_PATH} ...")
model = keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# ------------------------------
# 2) Load validation dataset
# ------------------------------
raw_test_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

class_names = raw_test_ds.class_names

# ⚠️ Make sure there is no '.DS_Store'
class_names = [c for c in class_names if not c.startswith(".")]

# Normalize exactly like training (if you used /255.0 rescaling)
test_ds = raw_test_ds.map(lambda x, y: (x / 255.0, y))

# ------------------------------
# 3) Run inference
# ------------------------------
y_true = np.concatenate([y.numpy() for x, y in test_ds], axis=0)
y_pred_logits = model.predict(test_ds)
y_pred = np.argmax(y_pred_logits, axis=1)

# ------------------------------
# 4) Metrics
# ------------------------------
cm = confusion_matrix(y_true, y_pred)
print(cm)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

print("\n📊 RESULTS")
print("----------------------------")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}\n")

print("Per-class breakdown:")
print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))
