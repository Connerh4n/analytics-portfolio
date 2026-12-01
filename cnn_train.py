#!/usr/bin/env python3
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt


DATA_DIR = "Concrete Crack Images for Classification"  
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

BATCH_SIZE = 32
IMG_SIZE = (227, 227) 


SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)


train_ds = image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

test_ds = image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names  
print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)


def build_model():
    model = models.Sequential([
        layers.Rescaling(1./255, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(),

        layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid")   # 二分类
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


model = build_model()
model.summary()


callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )
]

history = model.fit(
    train_ds,
    validation_data=test_ds,  
    epochs=5,
    callbacks=callbacks
)


plt.figure()
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val/Test Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
loss_plot_path = os.path.join(OUT_DIR, "loss_curves.png")
plt.savefig(loss_plot_path)
plt.close()
print("Saved loss curves to:", loss_plot_path)


def collect_preds_labels(dataset):
    y_true = []
    y_pred = []
    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        preds_bin = (preds.flatten() > 0.5).astype("int32")
        y_pred.extend(list(preds_bin))
        y_true.extend(list(labels.numpy()))
    return np.array(y_true), np.array(y_pred)



y_train_true, y_train_pred = collect_preds_labels(train_ds)
cm_train = confusion_matrix(y_train_true, y_train_pred)


y_test_true, y_test_pred = collect_preds_labels(test_ds)
cm_test = confusion_matrix(y_test_true, y_test_pred)


def plot_confusion_matrix(cm, class_names, title, out_path):
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, cm[i, j],
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


cm_train_img = os.path.join(OUT_DIR, "confusion_matrix_train.png")
cm_test_img = os.path.join(OUT_DIR, "confusion_matrix_test.png")

plot_confusion_matrix(cm_train, class_names, "Train Confusion Matrix", cm_train_img)
plot_confusion_matrix(cm_test, class_names, "Test Confusion Matrix", cm_test_img)

print("Saved train confusion matrix to:", cm_train_img)
print("Saved test confusion matrix to :", cm_test_img)


test_loss, test_acc = model.evaluate(test_ds, verbose=0)
train_loss, train_acc = model.evaluate(train_ds, verbose=0)

metrics_txt = os.path.join(OUT_DIR, "metrics.txt")
with open(metrics_txt, "w") as f:
    f.write("=== Train Metrics ===\n")
    f.write(f"Train Loss: {train_loss:.4f}\n")
    f.write(f"Train Accuracy: {train_acc:.4f}\n\n")

    f.write("=== Test Metrics ===\n")
    f.write(f"Test Loss: {test_loss:.4f}\n")
    f.write(f"Test Accuracy: {test_acc:.4f}\n\n")

    f.write("=== Train Confusion Matrix ===\n")
    f.write(str(cm_train) + "\n\n")

    f.write("=== Test Confusion Matrix ===\n")
    f.write(str(cm_test) + "\n\n")

    f.write("=== Classification Report (Test) ===\n")
    f.write(classification_report(
        y_test_true, y_test_pred,
        target_names=class_names,
        digits=4
    ))

print("Saved metrics to:", metrics_txt)


model_path = os.path.join(OUT_DIR, "cnn_crack_model.h5")
model.save(model_path)
print("Saved model to:", model_path)
