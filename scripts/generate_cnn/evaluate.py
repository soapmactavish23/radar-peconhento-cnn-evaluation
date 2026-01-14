import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path("../../data/split")
IMG_SIZE = (224,224)
BATCH = 16

def main():
    gen = ImageDataGenerator(rescale=1./255)
    test = gen.flow_from_directory(DATA_DIR/"test", target_size=IMG_SIZE, batch_size=BATCH, class_mode="categorical", shuffle=False)

    model = tf.keras.models.load_model("../../models/mobilenetv2.keras")
    pred = model.predict(test).argmax(axis=1)

    print(classification_report(test.classes, pred, target_names=test.class_indices))

    cm = confusion_matrix(test.classes, pred)
    sns.heatmap(cm, annot=True, fmt="d")
    plt.savefig("confusion_mobilenetv2.png")

if __name__ == "__main__":
    main()
