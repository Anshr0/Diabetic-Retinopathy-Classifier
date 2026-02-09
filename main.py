import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn
import pandas as pd
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import categorical_crossentropy
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import image_dataset_from_directory
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# Data Preparation

# Get the csv data
train_data = pd.read_csv("./data/train.csv")
valid_data = pd.read_csv("./data/valid.csv")
test_data = pd.read_csv("./data/test.csv")

# Get the number of times each class appears in the data
train_class_occurrences = train_data["diagnosis"].value_counts()
valid_class_occurrences = valid_data["diagnosis"].value_counts()
test_class_occurrences = test_data["diagnosis"].value_counts()

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
seaborn.barplot(x=train_class_occurrences.index, y=train_class_occurrences.values)
plt.title("Training Data Distribution")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Samples")

plt.subplot(1, 3, 2)
seaborn.barplot(x=valid_class_occurrences.index, y=valid_class_occurrences.values)
plt.title("Validation Data Distribution")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Samples")

plt.subplot(1, 3, 3)
seaborn.barplot(x=test_class_occurrences.index, y=test_class_occurrences.values)
plt.title("Test Data Distribution")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Samples")

plt.show()



# Load Image Data

# Training data generator with augmentation to reduce overfitting
train_gen = ImageDataGenerator(
    rescale=1/255.,
    rotation_range=20,          # Randomly rotate images
    width_shift_range=0.2,      # Randomly shift images horizontally
    height_shift_range=0.2,     # Randomly shift images vertically
    horizontal_flip=True,       # Randomly flip images horizontally
    zoom_range=0.15,            # Randomly zoom in/out
    fill_mode='nearest'         # Fill in missing pixels after transformations
)

# Makes all the pixel values in the images range from 0-1 rather than 0-255
gen = ImageDataGenerator(rescale=1/255.)

for df in [train_data, valid_data, test_data]:
    df["id_code"] = df["id_code"] + ".png"
train_data["diagnosis"] = train_data["diagnosis"].astype(str)
valid_data["diagnosis"] = valid_data["diagnosis"].astype(str)
test_data["diagnosis"] = test_data["diagnosis"].astype(str)

train_image_data = gen.flow_from_dataframe(
    dataframe=train_data,
    directory="./data/train_images",
    x_col="id_code",
    y_col="diagnosis",
    target_size=(224, 244),
    batch_size=32,
    class_mode="categorical",
    shuffle=True
)

valid_image_data = gen.flow_from_dataframe(
    dataframe=valid_data,
    directory="./data/val_images",
    x_col="id_code",
    y_col="diagnosis",
    target_size=(224, 244),
    batch_size=32,
    class_mode="categorical",
    shuffle=True
)

test_image_data = gen.flow_from_dataframe(
    dataframe=test_data,
    directory="./data/test_images",
    x_col="id_code",
    y_col="diagnosis",
    target_size=(224, 244),
    batch_size=1,
    class_mode="categorical",
    shuffle=False
)


# Calculate class weights to handle imbalanced dataset
# This gives higher weight to minority classes so the model pays more attention to them
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_data['diagnosis'].astype(int)),
    y=train_data['diagnosis'].astype(int)
)

# Convert to dictionary format required by Keras
class_weight_dict = dict(enumerate(class_weights))
for class_idx, weight in class_weight_dict.items():
    class_count = train_class_occurrences.get(class_idx, 0)
    print(f"  Class {class_idx}: weight={weight:.4f} (count={class_count})")



# Create the model

model = Sequential([
    # First Layer
    Conv2D(filters=32, kernel_size=(3,3), activation="relu", padding='same', input_shape=(224, 244, 3)),
    MaxPooling2D(),

    # Second Layer
    Conv2D(filters=64, kernel_size=(3,3), activation="relu", padding='same'),
    MaxPooling2D(),

    # Third Layer
    Conv2D(filters=128, kernel_size=(3,3), activation="relu", padding='same'),
    MaxPooling2D(),

    # Flatten and add dropout to prevent overfitting
    Flatten(),
    Dense(units=128, activation="relu"),
    Dropout(0.4),

    # Output layer
    Dense(units=5, activation="softmax") # Output layer
])

# Compile the model
model.compile(optimizer=Adam(), loss="categorical_crossentropy", metrics=["accuracy"])
# model.summary()

# Train the model with class weights to handle imbalanced data
history = model.fit(
    train_image_data,
    validation_data=valid_image_data,
    epochs=30,
    class_weight=class_weight_dict
)

# Visualize training history
plt.figure(figsize=(15, 5))

# Plot accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Plot loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()



# Predictions and Confusion Matrix

# Get and round predictions from model
predictions = model.predict(test_image_data)
rounded_predictions = np.argmax(predictions, axis=1)

# Create confusion matrix
confusion_matrix = confusion_matrix(y_true=test_image_data.classes, y_pred=rounded_predictions)

# Plot confusion matrix
plt.figure(figsize=(15, 5))
seaborn.heatmap(
    confusion_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=range(5), yticklabels=range(5)
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("True Class")

plt.show()