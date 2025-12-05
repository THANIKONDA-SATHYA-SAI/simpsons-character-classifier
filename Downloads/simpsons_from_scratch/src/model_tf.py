import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def build_simpsons_model(input_shape=(224, 224, 3), num_classes=42, base_trainable=False):
    """
    Keras model for Simpsons classification using MobileNetV2 backbone.
    All preprocessing is done INSIDE the model so that external code
    (like your professor's evaluation notebook) can just pass raw images.
    """
    inputs = keras.Input(shape=input_shape, name="input_image")

    # MobileNetV2 expects 0–255 RGB images and handles scaling internally.
    # This call normalizes to the range the pretrained weights expect.
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

    # Pretrained MobileNetV2 backbone (no top classification layer)
    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape
    )
    base_model.trainable = base_trainable  # start frozen; you can unfreeze later to fine-tune

    x = base_model(x, training=False)  # keep BN layers in inference mode if frozen
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="simpsons_mobilenetv2")
    return model

