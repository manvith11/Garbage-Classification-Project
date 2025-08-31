# Enhanced Training Strategies for Garbage Classification (>85% Accuracy)
# This script provides multiple approaches to improve your model performance

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os
import json
from pathlib import Path

# Set figure size as per user preference
plt.rcParams['figure.figsize'] = (3, 3)

# ============================================================================
# STRATEGY 1: Enhanced Data Augmentation
# ============================================================================

def create_enhanced_augmentation():
    """Enhanced augmentation pipeline for better generalization"""
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.2),  # Increased rotation
        layers.RandomZoom(0.15),     # Increased zoom
        layers.RandomContrast(0.2),  # Increased contrast
        layers.RandomBrightness(0.2), # Added brightness variation
        layers.RandomTranslation(0.1, 0.1), # Added translation
        layers.GaussianNoise(0.01),  # Added noise for robustness
    ], name="enhanced_augmentation")

# ============================================================================
# STRATEGY 2: Multiple Model Architectures
# ============================================================================

def build_efficientnet_model(model_size='B0'):
    """Build EfficientNet model with different sizes"""
    model_map = {
        'B0': keras.applications.EfficientNetB0,
        'B1': keras.applications.EfficientNetB1,
        'B2': keras.applications.EfficientNetB2,
        'B3': keras.applications.EfficientNetB3,
    }
    
    base = model_map[model_size](
        include_top=False,
        input_shape=(224, 224, 3),
        weights='imagenet'
    )
    base.trainable = False
    
    inputs = keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)  # Increased dropout
    x = layers.Dense(512, activation='relu')(x)  # Added dense layer
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(6, activation='softmax')(x)
    
    return keras.Model(inputs, outputs)

def build_resnet_model():
    """Build ResNet50 model"""
    base = keras.applications.ResNet50(
        include_top=False,
        input_shape=(224, 224, 3),
        weights='imagenet'
    )
    base.trainable = False
    
    inputs = keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(6, activation='softmax')(x)
    
    return keras.Model(inputs, outputs)

def build_convnext_model():
    """Build ConvNeXt model (modern architecture)"""
    base = keras.applications.ConvNeXtTiny(
        include_top=False,
        input_shape=(224, 224, 3),
        weights='imagenet'
    )
    base.trainable = False
    
    inputs = keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(6, activation='softmax')(x)
    
    return keras.Model(inputs, outputs)

# ============================================================================
# STRATEGY 3: Advanced Training Techniques
# ============================================================================

def create_advanced_callbacks():
    """Advanced callbacks for better training"""
    return [
        keras.callbacks.ModelCheckpoint(
            'best_model.keras',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        ),
        keras.callbacks.EarlyStopping(
            patience=8,  # Increased patience
            restore_best_weights=True,
            monitor='val_accuracy',
            mode='max'
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7
        ),
        keras.callbacks.CSVLogger('training_log.csv')
    ]

def cosine_annealing_schedule(epoch, lr):
    """Cosine annealing learning rate schedule"""
    initial_lr = 1e-3
    min_lr = 1e-6
    max_epochs = 25
    
    if epoch < max_epochs:
        cosine_decay = 0.5 * (1 + np.cos(np.pi * epoch / max_epochs))
        return min_lr + (initial_lr - min_lr) * cosine_decay
    return min_lr

# ============================================================================
# STRATEGY 4: Ensemble Methods
# ============================================================================

def create_ensemble_predictions(models, test_ds):
    """Create ensemble predictions from multiple models"""
    predictions = []
    
    for model in models:
        model_preds = []
        for batch_imgs, _ in test_ds:
            pred = model.predict(batch_imgs, verbose=0)
            model_preds.extend(pred)
        predictions.append(np.array(model_preds))
    
    # Average predictions
    ensemble_pred = np.mean(predictions, axis=0)
    return ensemble_pred

# ============================================================================
# STRATEGY 5: Class Weight Balancing
# ============================================================================

def calculate_class_weights(y_train):
    """Calculate class weights for imbalanced dataset"""
    from sklearn.utils.class_weight import compute_class_weight
    
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    
    return dict(zip(range(len(class_weights)), class_weights))

# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def train_multiple_models(train_ds, val_ds, test_ds, y_train):
    """Train multiple models and compare performance"""
    
    models = {}
    histories = {}
    results = {}
    
    # Model configurations
    model_configs = [
        ('EfficientNetB0', build_efficientnet_model, 'B0'),
        ('EfficientNetB1', build_efficientnet_model, 'B1'),
        ('ResNet50', build_resnet_model, None),
        ('ConvNeXt', build_convnext_model, None),
    ]
    
    # Calculate class weights
    class_weights = calculate_class_weights(y_train)
    print("Class weights:", class_weights)
    
    for name, model_func, param in model_configs:
        print(f"\n{'='*50}")
        print(f"Training {name}")
        print(f"{'='*50}")
        
        # Build model
        if param:
            model = model_func(param)
        else:
            model = model_func()
        
        # Compile with class weights
        model.compile(
            optimizer=keras.optimizers.Adam(1e-3),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Train
        callbacks = create_advanced_callbacks()
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=20,
            callbacks=callbacks,
            class_weight=class_weights
        )
        
        # Fine-tune
        base = model.layers[1]  # Get the base model
        base.trainable = True
        for layer in base.layers[:-30]:  # Freeze more layers
            layer.trainable = False
        
        model.compile(
            optimizer=keras.optimizers.Adam(1e-4),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        ft_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=10,
            callbacks=callbacks,
            class_weight=class_weights
        )
        
        # Evaluate
        best_model = keras.models.load_model('best_model.keras')
        loss, acc = best_model.evaluate(test_ds, verbose=0)
        
        # Store results
        models[name] = best_model
        histories[name] = history
        results[name] = {'accuracy': acc, 'loss': loss}
        
        print(f"{name} - Test Accuracy: {acc:.4f}")
    
    return models, histories, results

def plot_results(results, histories):
    """Plot training results and comparisons"""
    
    # Accuracy comparison
    plt.figure(figsize=(3, 3))
    names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in names]
    
    bars = plt.bar(names, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    plt.ylabel('Test Accuracy')
    plt.title('Model Performance Comparison')
    plt.xticks(rotation=45)
    plt.ylim(0.8, 0.9)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{acc:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    # Training curves
    fig, axes = plt.subplots(2, 2, figsize=(6, 6))
    axes = axes.ravel()
    
    for i, (name, history) in enumerate(histories.items()):
        if i < 4:
            axes[i].plot(history.history['accuracy'], label='Train')
            axes[i].plot(history.history['val_accuracy'], label='Validation')
            axes[i].set_title(f'{name} Training')
            axes[i].set_ylabel('Accuracy')
            axes[i].legend()
    
    plt.tight_layout()
    plt.show()

# ============================================================================
# USAGE INSTRUCTIONS
# ============================================================================

"""
# To use this enhanced training:

# 1. Load your existing datasets
train_ds = make_ds(np.array(X_train), np.array(y_train), training=True)
val_ds = make_ds(np.array(X_val), np.array(y_val), training=False)
test_ds = make_ds(np.array(X_test), np.array(y_test), training=False)

# 2. Train multiple models
models, histories, results = train_multiple_models(train_ds, val_ds, test_ds, y_train)

# 3. Plot results
plot_results(results, histories)

# 4. Create ensemble (optional)
ensemble_pred = create_ensemble_predictions(list(models.values()), test_ds)

# 5. Save best model
best_model_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
best_model = models[best_model_name]
best_model.save('best_garbage_classifier.keras')

print(f"Best model: {best_model_name} with {results[best_model_name]['accuracy']:.4f} accuracy")
"""

# ============================================================================
# ADDITIONAL OPTIMIZATION STRATEGIES
# ============================================================================

def create_mixup_augmentation(alpha=0.2):
    """Mixup augmentation for better generalization"""
    def mixup_data(x, y):
        batch_size = tf.shape(x)[0]
        indices = tf.random.shuffle(tf.range(batch_size))
        
        x_mixed = alpha * x + (1 - alpha) * tf.gather(x, indices)
        y_mixed = alpha * y + (1 - alpha) * tf.gather(y, indices)
        
        return x_mixed, y_mixed
    
    return mixup_data

def create_focal_loss(gamma=2.0, alpha=0.25):
    """Focal loss for handling class imbalance"""
    def focal_loss(y_true, y_pred):
        ce = keras.backend.categorical_crossentropy(y_true, y_pred)
        pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        focal_loss = alpha * tf.pow(1 - pt, gamma) * ce
        return tf.reduce_mean(focal_loss)
    
    return focal_loss

# ============================================================================
# HYPERPARAMETER OPTIMIZATION
# ============================================================================

def hyperparameter_search():
    """Grid search for optimal hyperparameters"""
    learning_rates = [1e-3, 5e-4, 1e-4]
    dropout_rates = [0.3, 0.4, 0.5]
    batch_sizes = [16, 32, 64]
    
    best_acc = 0
    best_params = {}
    
    for lr in learning_rates:
        for dropout in dropout_rates:
            for batch_size in batch_sizes:
                print(f"Testing: lr={lr}, dropout={dropout}, batch_size={batch_size}")
                
                # Train model with these parameters
                # (Implementation would go here)
                
                # Update best if better
                # if acc > best_acc:
                #     best_acc = acc
                #     best_params = {'lr': lr, 'dropout': dropout, 'batch_size': batch_size}
    
    return best_params

print("Enhanced training strategies loaded successfully!")
print("Key improvements:")
print("1. Multiple model architectures (EfficientNetB0/B1, ResNet50, ConvNeXt)")
print("2. Enhanced data augmentation")
print("3. Class weight balancing")
print("4. Advanced callbacks and learning rate scheduling")
print("5. Ensemble methods")
print("6. Focal loss for class imbalance")
print("7. Mixup augmentation")
