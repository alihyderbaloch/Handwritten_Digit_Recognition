
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Load test dataset
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Preprocess test images
x_test = x_test.astype("float32") / 255.0
x_test = np.expand_dims(x_test, axis=-1)

# Load trained CNN
model = tf.keras.models.load_model("digit_model.keras")

# Evaluate model
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=1)

print("\nTest Accuracy:", round(test_accuracy * 100, 2), "%")
print("Test Loss:", round(test_loss, 4))

# Generate predictions
predictions = model.predict(x_test, verbose=1)
y_pred = np.argmax(predictions, axis=1)

# Precision, Recall and F1-score
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=range(10)
)

display.plot(cmap="Blues", values_format="d")
plt.title("MNIST Confusion Matrix")
plt.show()
