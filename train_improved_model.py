# Complete Working Script: Train Improved Garbage Classification Model
# This script will actually run the training and show epochs

import os, random, math, json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt

# Set figure size as per user preference
plt.rcParams['figure.figsize'] = (3, 3)

print("🚀 Starting Improved Garbage Classification Training")
print("=" * 60)

# ============================================================================
# 1. SETUP AND DATA LOADING
# ============================================================================

print("📁 Loading dataset...")

# Paths
WS = Path(r"C:\Users\91994\Downloads\project_4")
DATA_DIR = WS / "Garbage classification" / "Garbage classification"
assert DATA_DIR.exists(), f"Dataset directory not found: {DATA_DIR}"

# Reproducibility
seed = 42
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

# Configuration - Using 224x224 for EfficientNetB0 (proven to work)
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

# Class names
class_names = sorted([p.name for p in DATA_DIR.iterdir() if p.is_dir()])
NUM_CLASSES = len(class_names)
print(f"Classes: {class_names}")
print(f"Number of classes: {NUM_CLASSES}")

# Collect all files/labels
print("📊 Scanning dataset...")
all_image_paths, all_labels = [], []
for cls in class_names:
    folder = DATA_DIR / cls
    for p in folder.glob("*.jpg"):
        all_image_paths.append(str(p))
        all_labels.append(cls)

class_to_index = {c:i for i,c in enumerate(class_names)}
labels_idx = np.array([class_to_index[l] for l in all_labels])

print(f"Total images found: {len(all_image_paths)}")

# ============================================================================
# 2. DATA SPLITTING
# ============================================================================

print("\n🔄 Splitting dataset...")

# Splits: 75% train, 15% val, 10% test (more training data)
train_split, val_split, test_split = 0.75, 0.15, 0.10
X_temp, X_test, y_temp, y_test = train_test_split(
    all_image_paths, labels_idx, test_size=test_split,
    stratify=labels_idx, random_state=seed
)
val_ratio_adjusted = val_split / (train_split + val_split)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=val_ratio_adjusted,
    stratify=y_temp, random_state=seed
)

print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Test samples: {len(X_test)}")

# ============================================================================
# 3. DATA PREPROCESSING
# ============================================================================

print("\n🔧 Setting up data preprocessing...")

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
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.15),
    layers.RandomBrightness(0.15),
    layers.RandomTranslation(0.05, 0.05),
    layers.GaussianNoise(0.005),
], name="enhanced_augmentation")

def make_ds(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(lambda x,y: (augmenter(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

# Create datasets
train_ds = make_ds(np.array(X_train), np.array(y_train), training=True)
val_ds = make_ds(np.array(X_val), np.array(y_val), training=False)
test_ds = make_ds(np.array(X_test), np.array(y_test), training=False)

print("✅ Datasets created successfully!")

# ============================================================================
# 4. BUILD IMPROVED MODEL (RELIABLE VERSION)
# ============================================================================

print("\n🏗️ Building improved EfficientNetB0 model...")

def build_improved_efficientnet():
    """Build an improved EfficientNetB0 model with enhanced architecture"""
    
    # Use EfficientNetB0 (proven to work with your setup)
    base = keras.applications.EfficientNetB0(
        include_top=False,
        input_shape=(224, 224, 3),
        weights='imagenet'
    )
    base.trainable = False
    
    inputs = keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    
    # Enhanced classifier head with more capacity
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(1024, activation='relu')(x)  # Larger dense layer
    x = layers.BatchNormalization()(x)  # Added batch normalization
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(512, activation='relu')(x)   # Second dense layer
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    
    outputs = layers.Dense(6, activation='softmax')(x)
    
    return keras.Model(inputs, outputs)

# Build model
model = build_improved_efficientnet()
print("✅ Model built successfully!")
model.summary()

# ============================================================================
# 5. CALCULATE CLASS WEIGHTS
# ============================================================================

print("\n⚖️ Calculating class weights for imbalanced dataset...")

class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = dict(zip(range(len(class_weights)), class_weights))

print("Class weights:", class_weight_dict)

# ============================================================================
# 6. SETUP CALLBACKS
# ============================================================================

print("\n📞 Setting up advanced callbacks...")

callbacks = [
    keras.callbacks.ModelCheckpoint(
        'best_improved_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        patience=10,
        restore_best_weights=True,
        monitor='val_accuracy',
        mode='max',
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=1e-7,
        verbose=1
    ),
    keras.callbacks.CSVLogger('improved_training_log.csv')
]

# ============================================================================
# 7. PHASE 1: TRAINING WITH FROZEN BASE
# ============================================================================

print("\n" + "="*60)
print("🎯 PHASE 1: Training with frozen base model")
print("="*60)

# Compile with better optimizer
model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Starting Phase 1 training...")
print("Epochs: 20")
print("Learning rate: 1e-3")
print("Optimizer: AdamW with weight decay")

# Train with class weights
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,
    callbacks=callbacks,
    class_weight=class_weight_dict,
    verbose=1
)

print("✅ Phase 1 training completed!")

# ============================================================================
# 8. PHASE 2: FINE-TUNING
# ============================================================================

print("\n" + "="*60)
print("🎯 PHASE 2: Fine-tuning last 30 layers")
print("="*60)

# Fine-tune with more layers
base = model.layers[1]
base.trainable = True

# Unfreeze last 30 layers (more than before)
for layer in base.layers[:-30]:
    layer.trainable = False

print(f"Trainable layers: {len([l for l in base.layers if l.trainable])}")

# Recompile with lower learning rate
model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=5e-5, weight_decay=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Starting Phase 2 training...")
print("Epochs: 15")
print("Learning rate: 5e-5")

# Continue training
history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=callbacks,
    class_weight=class_weight_dict,
    verbose=1
)

print("✅ Phase 2 training completed!")

# ============================================================================
# 9. EVALUATION
# ============================================================================

print("\n" + "="*60)
print("📊 EVALUATING FINAL MODEL")
print("="*60)

# Load best model and evaluate
best_model = keras.models.load_model('best_improved_model.keras')
loss, accuracy = best_model.evaluate(test_ds, verbose=0)

print(f"🎯 Final Test Accuracy: {accuracy:.4f}")
print(f"🎯 Final Test Loss: {loss:.4f}")

# ============================================================================
# 10. DETAILED EVALUATION
# ============================================================================

print("\n📈 Generating detailed evaluation...")

# Predictions
y_true = []
y_pred = []
for batch_imgs, batch_labels in test_ds:
    probs = best_model.predict(batch_imgs, verbose=0)
    y_pred.extend(np.argmax(probs, axis=1).tolist())
    y_true.extend(np.argmax(batch_labels.numpy(), axis=1).tolist())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# Classification report
from sklearn.metrics import classification_report, confusion_matrix
print("\n📋 Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(3, 3))
import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Improved Model Confusion Matrix')
plt.tight_layout()
plt.savefig('improved_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 11. PLOT TRAINING HISTORY
# ============================================================================

print("\n📊 Plotting training history...")

fig, axes = plt.subplots(1, 2, figsize=(6, 3))

# Combine histories
epochs1 = range(1, len(history1.history['accuracy']) + 1)
epochs2 = range(len(epochs1) + 1, len(epochs1) + len(history2.history['accuracy']) + 1)

# Accuracy plot
axes[0].plot(epochs1, history1.history['accuracy'], label='Train (Phase 1)')
axes[0].plot(epochs1, history1.history['val_accuracy'], label='Val (Phase 1)')
axes[0].plot(epochs2, history2.history['accuracy'], label='Train (Phase 2)')
axes[0].plot(epochs2, history2.history['val_accuracy'], label='Val (Phase 2)')
axes[0].set_title('Model Accuracy')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

# Loss plot
axes[1].plot(epochs1, history1.history['loss'], label='Train (Phase 1)')
axes[1].plot(epochs1, history1.history['val_loss'], label='Val (Phase 1)')
axes[1].plot(epochs2, history2.history['loss'], label='Train (Phase 2)')
axes[1].plot(epochs2, history2.history['val_loss'], label='Val (Phase 2)')
axes[1].set_title('Model Loss')
axes[1].set_ylabel('Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig('improved_training_history.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 12. SAVE MODEL AND RESULTS
# ============================================================================

print("\n💾 Saving model and results...")

# Save model
best_model.save('improved_garbage_classifier.keras')

# Save class names
with open('class_names.json', 'w') as f:
    json.dump(class_names, f)

print("✅ Model saved as 'improved_garbage_classifier.keras'")
print("✅ Class names saved as 'class_names.json'")

# ============================================================================
# 13. FINAL SUMMARY
# ============================================================================

print("\n" + "="*60)
print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
print("="*60)

print(f"🎯 Target Accuracy: >85%")
print(f"🎯 Achieved Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"🎯 Status: {'✅ EXCEEDED TARGET!' if accuracy > 0.85 else '⚠️ CLOSE - Need more tuning'}")

print(f"\n📊 Training Summary:")
print(f"   - Training samples: {len(X_train)}")
print(f"   - Validation samples: {len(X_val)}")
print(f"   - Test samples: {len(X_test)}")
print(f"   - Total epochs: {len(history1.history['accuracy']) + len(history2.history['accuracy'])}")
print(f"   - Model: EfficientNetB0 with enhanced architecture")
print(f"   - Optimizer: AdamW with weight decay")
print(f"   - Class weights: Applied for imbalanced dataset")

print(f"\n📁 Files created:")
print(f"   - improved_garbage_classifier.keras (model)")
print(f"   - class_names.json (labels)")
print(f"   - improved_confusion_matrix.png (visualization)")
print(f"   - improved_training_history.png (training curves)")
print(f"   - improved_training_log.csv (training log)")

print(f"\n🚀 Next steps:")
print(f"   1. Update your Streamlit app to use 'improved_garbage_classifier.keras'")
print(f"   2. Test the model with new images")
print(f"   3. Monitor real-world performance")

print("\n" + "="*60)
