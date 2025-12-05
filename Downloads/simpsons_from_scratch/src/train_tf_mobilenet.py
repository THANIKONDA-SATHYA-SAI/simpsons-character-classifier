import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks
from model_tf import build_simpsons_model

# ===== Paths =====
TRAIN_DIR = "data/splits/train"
VAL_DIR   = "data/splits/val"
EXPORT_DIR = "exports"

# ===== Hyperparameters =====
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 25        # you can increase to ~35–40 if training time is OK
NUM_CLASSES = 42
LR = 3e-4

os.makedirs(EXPORT_DIR, exist_ok=True)

# ===== Load datasets (RAW images, no manual normalization) =====
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

val_ds = keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

# Optional: data pipeline optimizations
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(1000).prefetch(AUTOTUNE)
val_ds   = val_ds.prefetch(AUTOTUNE)

# ===== Build model =====
model = build_simpsons_model(
    input_shape=IMG_SIZE + (3,),
    num_classes=NUM_CLASSES,
    base_trainable=False  # start with backbone frozen
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ===== Callbacks =====
early_stop = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

ckpt_path = os.path.join(EXPORT_DIR, "best_simpsons_model_tf.keras")
model_ckpt = callbacks.ModelCheckpoint(
    ckpt_path,
    monitor="val_accuracy",
    save_best_only=True,
    save_weights_only=False,
    verbose=1
)

# ===== Train =====
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, model_ckpt]
)

# Save final model in the format your professor expects
final_path = os.path.join(EXPORT_DIR, "simpsons_model_tf.keras")
model.save(final_path)
print(f"\n✅ Training complete. Model saved to {final_path}")
print(f"Best checkpoint saved to {ckpt_path}")

