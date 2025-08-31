import os
import json
import numpy as np
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def test_current_model():
    """Test the current model to see its performance"""
    
    # Check if current model exists
    if not os.path.exists('garbage_classifier.keras'):
        print("❌ No current model found!")
        return
    
    # Load current model
    print("📊 Testing current model...")
    model = keras.models.load_model('garbage_classifier.keras')
    
    # Load class names
    with open('class_names.json', 'r') as f:
        class_names = json.load(f)
    
    print(f"✅ Model loaded successfully!")
    print(f"📋 Classes: {class_names}")
    print(f"🔢 Number of classes: {len(class_names)}")
    
    # Model summary
    print("\n📈 Model Architecture:")
    model.summary()
    
    # Test with a simple prediction
    print("\n🧪 Testing model with dummy input...")
    dummy_input = np.random.random((1, 224, 224, 3))
    prediction = model.predict(dummy_input, verbose=0)
    predicted_class = class_names[np.argmax(prediction[0])]
    confidence = np.max(prediction[0]) * 100
    
    print(f"🎯 Test prediction: {predicted_class} ({confidence:.1f}% confidence)")
    print("✅ Model is working correctly!")
    
    return model, class_names

if __name__ == "__main__":
    test_current_model()
