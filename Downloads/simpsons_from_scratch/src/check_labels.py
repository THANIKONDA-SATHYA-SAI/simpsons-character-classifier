from tensorflow import keras

train_ds = keras.utils.image_dataset_from_directory(
    "data/splits/train",
    image_size=(224,224),
    shuffle=False
)
val_ds = keras.utils.image_dataset_from_directory(
    "data/splits/val",
    image_size=(224,224),
    shuffle=False
)

print("TRAIN:", train_ds.class_names)
print("VAL:", val_ds.class_names)

