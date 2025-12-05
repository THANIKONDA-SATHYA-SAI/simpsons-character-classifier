import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks
from sklearn.utils import compute_class_weight
from model_tf import TinySimpsonsCNN_TF  # Custom model (keep if you're using your CNN)

# Paths
TRAIN_DIR = "data/splits/train"
VAL_DIR = "data/splits/val"
EXPORT_DIR = "exports"

# Hyperparameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30
LR = 3e-4
NUM_CLASSES = 42  # MUST match your label_map.json

# ---- Load datasets ----
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
)

# ---- Data augmentation ----
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.2),
])

# Prefetch for speed
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(1000).map(lambda x, y: (data_augmentation(x), y)).prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# ---- Class weighting (handles imbalance) ----
all_labels = np.concatenate([y.numpy() for _, y in train_ds])
class_weights = compute_class_weight('balanced', classes=np.unique(all_labels), y=all_labels)
class_weight_dict = dict(enumerate(class_weights))

# ---- Option 1: Tiny CNN (your custom model) ----
use_tiny_cnn = True  # Change to False to switch to MobileNetV2

if use_tiny_cnn:
    model = TinySimpsonsCNN_TF(input_shape=IMG_SIZE + (3,), num_classes=NUM_CLASSES)

# ---- Option 2: MobileNetV2 backbone (pretrained) ----
else:
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Input
    from tensorflow.keras import Model

    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=IMG_SIZE + (3,))
    base_model.trainable = False  # Freeze backbone

    inputs = Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs, outputs)

# ---- Compile model ----
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ---- Callbacks ----
early_stop = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=7,
    restore_best_weights=True
)

ckpt_path = os.path.join(EXPORT_DIR, "best_tf_model.keras")
model_ckpt = callbacks.ModelCheckpoint(
    ckpt_path,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# ---- Train model ----
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, model_ckpt],
    class_weight=class_weight_dict
)

# ---- Save model ----
model.save(os.path.join(EXPORT_DIR, "simpsons_model_tf.keras"))

print("\n🎉 Training complete!")
print(f"📁 Best model saved at: {ckpt_path}")
