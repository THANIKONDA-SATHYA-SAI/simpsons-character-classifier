import os
import tensorflow as tf
from tensorflow.keras import layers, callbacks
from tensorflow.keras.applications import MobileNetV2

TRAIN_DIR = "data/splits/train"
VAL_DIR   = "data/splits/val"
EXPORT_DIR = "exports"

IMG_SIZE = (256, 256)
BATCH_SIZE = 32
EPOCHS = 40
NUM_CLASSES = 42

# -----------------------------------------
# 1. DATASET + STRONG AUGMENTATION
# -----------------------------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.10),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.25),
])

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

AUTOTUNE = tf.data.AUTOTUNE

# Normalize + augment
train_ds = (
    train_ds
    .map(lambda x, y: (data_augmentation(x) / 255.0, y))
    .shuffle(1000)
    .prefetch(AUTOTUNE)
)

val_ds = val_ds.map(lambda x, y: (x / 255.0, y)).prefetch(AUTOTUNE)

# -----------------------------------------
# 2. BASE MODEL + PARTIAL UNFREEZE
# -----------------------------------------
base_model = MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet"
)

# Freeze most, unfreeze last 20 layers
for layer in base_model.layers[:-20]:
    layer.trainable = False
for layer in base_model.layers[-20:]:
    layer.trainable = True

# -----------------------------------------
# 3. BUILD CLASSIFIER HEAD
# -----------------------------------------
inputs = layers.Input(shape=IMG_SIZE + (3,))
x = base_model(inputs, training=True)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.30)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

# -----------------------------------------
# 4. COSINE LEARNING RATE DECAY
# -----------------------------------------
initial_lr = 3e-4
lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
    initial_learning_rate=initial_lr,
    first_decay_steps=500
)

optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

model.compile(
    optimizer=optimizer,
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------------------
# 5. CALLBACKS
# -----------------------------------------
early_stop = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

ckpt_path = os.path.join(EXPORT_DIR, "simpsons_super_tf.keras")

model_ckpt = callbacks.ModelCheckpoint(
    ckpt_path,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# -----------------------------------------
# 6. TRAIN
# -----------------------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, model_ckpt]
)

print("\n�� Super training complete! Best model saved to:", ckpt_path)

