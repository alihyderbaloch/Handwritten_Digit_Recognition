
import tensorflow as tf
from tensorflow.keras import layers, models

def build_model():

    model = models.Sequential([

        # Input image: 28 x 28 x 1
        layers.Input(shape=(28, 28, 1)),

        # First convolution block
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Second convolution block
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Convert feature maps into a vector
        layers.Flatten(),

        # Fully connected layer
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),

        # Output: 10 digit classes (0–9)
        layers.Dense(10, activation="softmax")
    ])

    # Configure model training
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
