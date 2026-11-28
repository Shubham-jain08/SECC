import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, BatchNormalization
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils import class_weight
import seaborn as sns
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 1. Load the Preprocessed Data
# -----------------------------------------------------------------------------
print("Loading preprocessed data...")
try:
    X_data = np.load('X_data.npy')
    y_data = np.load('y_data.npy')
except FileNotFoundError:
    print("\nError: X_data.npy or y_data.npy not found.")
    exit()

print("Data loaded successfully.")

# -----------------------------------------------------------------------------
# 2. Split Data into Training and Testing Sets
# -----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_data, y_data, test_size=0.2, random_state=42, stratify=y_data
)
print("\nData split into training and testing sets.")

# -----------------------------------------------------------------------------
# 3. Calculate Class Weights to handle data imbalance
# -----------------------------------------------------------------------------
weights = class_weight.compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights = dict(enumerate(weights))
print(f"Calculated Class Weights: {class_weights}")


# -----------------------------------------------------------------------------
# 4. **NEW**: Build a Deeper, More Robust Model Architecture
# -----------------------------------------------------------------------------
input_shape = (X_train.shape[1], X_train.shape[2])

model = Sequential([
    # First Convolutional Block
    Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
    BatchNormalization(), # Helps stabilize training
    MaxPooling1D(pool_size=2),

    # Second Convolutional Block
    Conv1D(filters=128, kernel_size=3, activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),

    # First LSTM Block
    LSTM(128, return_sequences=True), # return_sequences=True to feed into the next LSTM
    Dropout(0.4),

    # Second LSTM Block
    LSTM(128, return_sequences=False), # return_sequences=False as it's the last one
    Dropout(0.4),

    # Fully connected layers for classification
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

# -----------------------------------------------------------------------------
# 5. Compile the Model
# -----------------------------------------------------------------------------
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

# -----------------------------------------------------------------------------
# 6. Train the Model
# -----------------------------------------------------------------------------
print("\nStarting model training with deeper architecture...")
# Increased epochs for a more complex model
history = model.fit(
    X_train, y_train,
    epochs=35,  # Increased from 30 to 35
    batch_size=64,
    validation_split=0.1,
    class_weight=class_weights,
    verbose=1
)
print("Model training complete.")

# -----------------------------------------------------------------------------
# 7. Evaluate and Save
# -----------------------------------------------------------------------------
print("\nEvaluating model on the test set...")
loss, accuracy = model.evaluate(X_test, y_test, verbose=1)
print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

model.save('fall_detection_model_v3.h5') # Saved as v3
print("\nModel saved successfully as 'fall_detection_model_v3.h5'")

print("\nGenerating classification report and confusion matrix...")
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Fall', 'Fall']))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Fall', 'Fall'], yticklabels=['Not Fall', 'Fall'])
plt.title('Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.show()