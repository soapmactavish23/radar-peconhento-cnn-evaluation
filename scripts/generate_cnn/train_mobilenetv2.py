import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from pathlib import Path

DATA_DIR = Path("../../data/split")
IMG_SIZE = (224,224)
BATCH = 16
EPOCHS = 15

def main():
    train_gen = ImageDataGenerator(rescale=1./255, rotation_range=15, horizontal_flip=True)
    val_gen   = ImageDataGenerator(rescale=1./255)

    train = train_gen.flow_from_directory(DATA_DIR/"train", target_size=IMG_SIZE, batch_size=BATCH, class_mode="categorical")
    val   = val_gen.flow_from_directory(DATA_DIR/"val", target_size=IMG_SIZE, batch_size=BATCH, class_mode="categorical")

    base = tf.keras.applications.MobileNetV2(weights="imagenet", include_top=False, input_shape=IMG_SIZE+(3,))
    base.trainable = False

    model = tf.keras.Sequential([
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(4, activation="softmax")
    ])

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train, validation_data=val, epochs=EPOCHS)

    Path("../../models").mkdir(exist_ok=True)
    model.save("models/mobilenetv2.keras")

if __name__ == "__main__":
    main()
