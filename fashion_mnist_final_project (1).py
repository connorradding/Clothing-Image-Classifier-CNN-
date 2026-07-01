# Fashion-MNIST Neural Network Final Project
# Python + TensorFlow/Keras code

import os
import random
import zipfile
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, classification_report

# -----------------------------
# 1. Basic setup
# -----------------------------
seed = 42
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

output_dir = "fashion_mnist_project_outputs"
os.makedirs(output_dir, exist_ok=True)

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

print("TensorFlow version:", tf.__version__)

# -----------------------------
# 2. Load dataset
# -----------------------------
(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

print("\nDataset shapes:")
print("x_train:", x_train.shape)
print("y_train:", y_train.shape)
print("x_test:", x_test.shape)
print("y_test:", y_test.shape)

# -----------------------------
# 3. Save image showing sample dataset items
# -----------------------------
plt.figure(figsize=(10, 10))
for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(class_names[y_train[i]], fontsize=8)
    plt.axis("off")
plt.suptitle("Sample Fashion-MNIST Clothing Images", fontsize=14)
plt.tight_layout()
plt.savefig(f"{output_dir}/dataset_sample_images.png", dpi=200)
plt.show()

# -----------------------------
# 4. Prepare the data
# -----------------------------
x_train_scaled = x_train.astype("float32") / 255.0
x_test_scaled = x_test.astype("float32") / 255.0

# Add channel dimension so the CNN sees each image as 28 x 28 x 1
x_train_scaled = np.expand_dims(x_train_scaled, -1)
x_test_scaled = np.expand_dims(x_test_scaled, -1)

print("\nPrepared data shapes:")
print("x_train_scaled:", x_train_scaled.shape)
print("x_test_scaled:", x_test_scaled.shape)

# -----------------------------
# 5. Build neural network model
# -----------------------------
model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),

    layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel summary:")
model.summary()

with open(f"{output_dir}/model_summary.txt", "w", encoding="utf-8") as f:
    model.summary(print_fn=lambda x: f.write(x + "\n"))

# -----------------------------
# 6. Train the model
# -----------------------------
history = model.fit(
    x_train_scaled,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

# -----------------------------
# 7. Evaluate the model
# -----------------------------
test_loss, test_accuracy = model.evaluate(x_test_scaled, y_test, verbose=0)

print("\nFinal Test Results")
print("Test loss:", round(test_loss, 4))
print("Test accuracy:", round(test_accuracy, 4))
print("Test accuracy percent:", round(test_accuracy * 100, 2), "%")

with open(f"{output_dir}/final_results.txt", "w", encoding="utf-8") as f:
    f.write("Final Test Results\n")
    f.write(f"Test loss: {round(test_loss, 4)}\n")
    f.write(f"Test accuracy: {round(test_accuracy, 4)}\n")
    f.write(f"Test accuracy percent: {round(test_accuracy * 100, 2)}%\n")

# -----------------------------
# 8. Accuracy graph
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training accuracy")
plt.plot(history.history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{output_dir}/accuracy_graph.png", dpi=200)
plt.show()

# -----------------------------
# 9. Loss graph
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{output_dir}/loss_graph.png", dpi=200)
plt.show()

# -----------------------------
# 10. Predictions and confusion matrix
# -----------------------------
pred_probs = model.predict(x_test_scaled)
pred_labels = np.argmax(pred_probs, axis=1)

cm = confusion_matrix(y_test, pred_labels)

plt.figure(figsize=(9, 8))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks(np.arange(10), class_names, rotation=45, ha="right")
plt.yticks(np.arange(10), class_names)

for i in range(10):
    for j in range(10):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)

plt.colorbar()
plt.tight_layout()
plt.savefig(f"{output_dir}/confusion_matrix.png", dpi=200)
plt.show()

report = classification_report(y_test, pred_labels, target_names=class_names)
print("\nClassification report:")
print(report)

with open(f"{output_dir}/classification_report.txt", "w", encoding="utf-8") as f:
    f.write(report)

# -----------------------------
# 11. Correct and incorrect prediction examples
# -----------------------------
correct_indices = np.where(pred_labels == y_test)[0]
incorrect_indices = np.where(pred_labels != y_test)[0]

selected_correct = correct_indices[:6]
selected_incorrect = incorrect_indices[:6]
selected_indices = np.concatenate([selected_correct, selected_incorrect])

plt.figure(figsize=(12, 6))
for i, idx in enumerate(selected_indices):
    plt.subplot(2, 6, i + 1)
    plt.imshow(x_test[idx], cmap="gray")
    actual = class_names[y_test[idx]]
    predicted = class_names[pred_labels[idx]]
    plt.title(f"Actual: {actual}\nPred: {predicted}", fontsize=8)
    plt.axis("off")

plt.suptitle("Correct and Incorrect Prediction Examples", fontsize=14)
plt.tight_layout()
plt.savefig(f"{output_dir}/prediction_examples.png", dpi=200)
plt.show()

print("\nPrediction examples:")
for i, idx in enumerate(selected_indices[:10]):
    actual = class_names[y_test[idx]]
    predicted = class_names[pred_labels[idx]]
    print(f"Example {i + 1}: Actual = {actual}, Predicted = {predicted}")

# -----------------------------
# 12. Save the trained model
# -----------------------------
model.save(f"{output_dir}/fashion_mnist_cnn_model.keras")

# -----------------------------
# 13. Zip all output files
# -----------------------------
zip_name = "fashion_mnist_project_outputs.zip"

with zipfile.ZipFile(zip_name, "w") as zipf:
    for root, dirs, files in os.walk(output_dir):
        for file in files:
            file_path = os.path.join(root, file)
            zipf.write(file_path)

print("\nDone. Output files were saved in:", output_dir)
print("Zipped output file:", zip_name)
