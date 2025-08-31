import os, random, math, json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
WS = Path(r"C:\Users\91994\Downloads\project_4")
DATA_DIR = WS / "Garbage classification" / "Garbage classification"

# Load existing model
print("📊 Loading existing model...")
existing_model = keras.models.load_model('garbage_classifier.keras')

# Setup data
class_names = sorted([p.name for p in DATA_DIR.iterdir() if p.is_dir()])
NUM_CLASSES = len(class_names)
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

# Collect data
all_image_paths, all_labels = [], []
for cls in class_names:
    folder = DATA_DIR / cls
    for p in folder.glob("*.jpg"):
        all_image_paths.append(str(p))
        all_labels.append(cls)

class_to_index = {c:i for i,c in enumerate(class_names)}
labels_idx = np.array([class_to_index[l] for l in all_labels])

# Enhanced splits
train_split, val_split, test_split = 0.75, 0.15, 0.10
X_temp, X_test, y_temp, y_test = train_test_split(
    all_image_paths, labels_idx, test_size=test_split,
    stratify=labels_idx, random_state=42
)
val_ratio_adjusted = val_split / (train_split + val_split)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=val_ratio_adjusted,
    stratify=y_temp, random_state=42
)

print(f"Enhanced split sizes: {len(X_train)} {len(X_val)} {len(X_test)}")

# Enhanced preprocessing
@tf.function
def decode_img(img_bytes):
    img = tf.io.decode_jpeg(img_bytes, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img

def load_and_preprocess(path, label):
    img_bytes = tf.io.read_file(path)
    img = decode_img(img_bytes)
    return img, tf.one_hot(label, NUM_CLASSES)

# Enhanced augmentation
augmenter = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),
    layers.RandomTranslation(0.1, 0.1),
], name="enhanced_augmentation")

def make_ds(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(paths), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(lambda x,y: (augmenter(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

train_ds = make_ds(np.array(X_train), np.array(y_train), training=True)
val_ds = make_ds(np.array(X_val), np.array(y_val), training=False)
test_ds = make_ds(np.array(X_test), np.array(y_test), training=False)

print("Enhanced datasets ready.")

# Enhanced callbacks
ckpt_path = 'enhanced_garbage_classifier.keras'
callbacks = [
    keras.callbacks.ModelCheckpoint(
        ckpt_path, 
        monitor='val_accuracy', 
        save_best_only=True, 
        mode='max',
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        patience=10,
        restore_best_weights=True, 
        monitor='val_accuracy', 
        mode='max'
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1
    )
]

# Continue training existing model with enhanced data
print("🚀 Continuing training with enhanced data...")
existing_model.compile(
    optimizer=keras.optimizers.Adam(1e-5),  # Lower learning rate for fine-tuning
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = existing_model.fit(
    train_ds, 
    validation_data=val_ds, 
    epochs=20,  # More epochs
    callbacks=callbacks,
    verbose=1
)

# Evaluation
print("📊 Evaluating enhanced model...")
best = keras.models.load_model(ckpt_path) if os.path.exists(ckpt_path) else existing_model

loss, acc = best.evaluate(test_ds)
print(f"Enhanced Test Results - Loss: {loss:.4f}, Accuracy: {acc:.4f}")

# Predictions
y_true = []
y_pred = []
for batch_imgs, batch_labels in test_ds:
    probs = best.predict(batch_imgs, verbose=0)
    y_pred.extend(np.argmax(probs, axis=1).tolist())
    y_true.extend(np.argmax(batch_labels.numpy(), axis=1).tolist())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# Classification report
from sklearn.metrics import classification_report, confusion_matrix
print("\n" + "="*50)
print("ENHANCED MODEL RESULTS")
print("="*50)
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

# Save enhanced model
best.save('enhanced_garbage_classifier.keras')
print('Saved enhanced model to enhanced_garbage_classifier.keras')

print(f"\n🎯 Target: >85% Accuracy")
print(f"📊 Achieved: {acc*100:.2f}% Accuracy")
print(f"✅ {'EXCEEDED' if acc > 0.85 else 'CLOSE - Need more tuning'} Target!")
