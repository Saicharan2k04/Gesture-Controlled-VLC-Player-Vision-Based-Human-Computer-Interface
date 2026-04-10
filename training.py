import pandas as pd
import glob
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import tensorflow as tf
from tensorflow.keras import layers, models
import joblib

# ============================================================================
#                   LOAD DATA
# ============================================================================
files = glob.glob("*.csv")
dataframes = [pd.read_csv(f) for f in files]
df = pd.concat(dataframes, ignore_index=True)

X = df.drop(columns=['label']).values
y = df['label'].values

# Label Encoding
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
num_classes = len(np.unique(y_encoded))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# CNN / RNN need 3D shape → (samples, timesteps, features)
X_train_3d = np.expand_dims(X_train, axis=-1)
X_test_3d = np.expand_dims(X_test, axis=-1)

# ============================================================================
#                     MODEL 1: CNN MODEL
# ============================================================================
def build_cnn(input_shape, num_classes):
    model = models.Sequential([
        layers.Conv1D(64, 3, activation='relu', input_shape=input_shape),
        layers.Conv1D(128, 3, activation='relu'),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        layers.Conv1D(256, 3, activation='relu'),
        layers.GlobalAveragePooling1D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model


cnn_model = build_cnn((X_train_3d.shape[1], 1), num_classes)
cnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("\n================= TRAINING CNN MODEL =================")
history_cnn = cnn_model.fit(
    X_train_3d, y_train, validation_data=(X_test_3d, y_test),
    epochs=20, batch_size=32, verbose=1
)

# CNN EVALUATION
y_pred_cnn = np.argmax(cnn_model.predict(X_test_3d), axis=1)
print("\nCNN Accuracy:", accuracy_score(y_test, y_pred_cnn))
print("\nCNN Classification Report:\n", classification_report(y_test, y_pred_cnn, target_names=label_encoder.classes_))

cnn_model.save("gesture_cnn_model.h5")


# ============================================================================
#                     MODEL 2: RNN (LSTM)
# ============================================================================
def build_rnn(input_shape, num_classes):
    model = models.Sequential([
        layers.LSTM(128, return_sequences=True, input_shape=input_shape),
        layers.LSTM(64),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model


rnn_model = build_rnn((X_train_3d.shape[1], 1), num_classes)
rnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("\n================= TRAINING RNN (LSTM) MODEL =================")
history_rnn = rnn_model.fit(
    X_train_3d, y_train, validation_data=(X_test_3d, y_test),
    epochs=20, batch_size=32, verbose=1
)

# RNN EVALUATION
y_pred_rnn = np.argmax(rnn_model.predict(X_test_3d), axis=1)
print("\nRNN Accuracy:", accuracy_score(y_test, y_pred_rnn))
print("\nRNN Classification Report:\n", classification_report(y_test, y_pred_rnn, target_names=label_encoder.classes_))

rnn_model.save("gesture_rnn_model.h5")


# ============================================================================
#                     MODEL 3: ANN (Dense MLP)
# ============================================================================
def build_ann(input_dim, num_classes):
    model = models.Sequential([
        layers.Dense(256, activation='relu', input_dim=input_dim),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model


ann_model = build_ann(X_train.shape[1], num_classes)
ann_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("\n================= TRAINING ANN MODEL =================")
history_ann = ann_model.fit(
    X_train, y_train, validation_data=(X_test, y_test),
    epochs=20, batch_size=32, verbose=1
)

# ANN EVALUATION
y_pred_ann = np.argmax(ann_model.predict(X_test), axis=1)
print("\nANN Accuracy:", accuracy_score(y_test, y_pred_ann))
print("\nANN Classification Report:\n", classification_report(y_test, y_pred_ann, target_names=label_encoder.classes_))

ann_model.save("gesture_ann_model.h5")


# ============================================================================
#              SAVE ENCODER
# ============================================================================
joblib.dump(label_encoder, "label_encoder.pkl")


# ============================================================================
#                     PLOT TRAINING CURVES
# ============================================================================
def plot_history(history, title):
    plt.figure(figsize=(10, 4))
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title(f"{title} - Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title(f"{title} - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()


plot_history(history_cnn, "CNN")
plot_history(history_rnn, "RNN")
plot_history(history_ann, "ANN")
