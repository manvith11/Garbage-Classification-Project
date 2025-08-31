# Improved Single Model Approach for >85% Accuracy
# This focuses on optimizing one model with advanced techniques

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight

# Set figure size as per user preference
plt.rcParams['figure.figsize'] = (3, 3)

def build_improved_efficientnet():
    """Build an improved EfficientNetB1 model with better architecture"""
    
    # Use EfficientNetB1 (larger than B0, better performance)
    base = keras.applications.EfficientNetB1(
        include_top=False,
        input_shape=(224, 224, 3),
        weights='imagenet'
    )
    base.trainable = False
    
    inputs = keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    
    # Enhanced classifier head
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(1024, activation='relu')(x)  # Larger dense layer
    x = layers.BatchNormalization()(x)  # Added batch normalization
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(512, activation='relu')(x)   # Second dense layer
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    
    outputs = layers.Dense(6, activation='softmax')(x)
    
    return keras.Model(inputs, outputs)

def create_advanced_augmentation():
    """Advanced augmentation pipeline"""
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.15),
        layers.RandomBrightness(0.15),
        layers.RandomTranslation(0.05, 0.05),
        layers.GaussianNoise(0.005),
    ], name="advanced_augmentation")

def create_advanced_callbacks():
    """Advanced callbacks for optimal training"""
    return [
        keras.callbacks.ModelCheckpoint(
            'best_improved_model.keras',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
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
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.CSVLogger('improved_training_log.csv')
    ]

def train_improved_model(train_ds, val_ds, test_ds, y_train):
    """Train the improved model with advanced techniques"""
    
    # Calculate class weights for imbalanced dataset
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = dict(zip(range(len(class_weights)), class_weights))
    
    print("Class weights:", class_weight_dict)
    
    # Build model
    model = build_improved_efficientnet()
    model.summary()
    
    # Compile with better optimizer
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Train with class weights
    callbacks = create_advanced_callbacks()
    
    print("Phase 1: Training with frozen base")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    # Fine-tune with more layers
    base = model.layers[1]
    base.trainable = True
    
    # Unfreeze last 40 layers (more than before)
    for layer in base.layers[:-40]:
        layer.trainable = False
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=5e-5, weight_decay=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Phase 2: Fine-tuning last 40 layers")
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    # Load best model and evaluate
    best_model = keras.models.load_model('best_improved_model.keras')
    loss, accuracy = best_model.evaluate(test_ds, verbose=0)
    
    print(f"\nFinal Test Accuracy: {accuracy:.4f}")
    print(f"Final Test Loss: {loss:.4f}")
    
    return best_model, history1, history2, accuracy

def plot_training_history(history1, history2):
    """Plot training history"""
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
    plt.show()

# Usage example:
"""
# Load your existing datasets
train_ds = make_ds(np.array(X_train), np.array(y_train), training=True)
val_ds = make_ds(np.array(X_val), np.array(y_val), training=False)
test_ds = make_ds(np.array(X_test), np.array(y_test), training=False)

# Train improved model
best_model, history1, history2, accuracy = train_improved_model(
    train_ds, val_ds, test_ds, y_train
)

# Plot results
plot_training_history(history1, history2)

# Save model
best_model.save('improved_garbage_classifier.keras')

print(f"Improved model achieved {accuracy:.4f} accuracy!")
"""
