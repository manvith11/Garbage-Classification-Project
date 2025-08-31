
import streamlit as st
import numpy as np
from PIL import Image
import json
from tensorflow import keras

st.set_page_config(page_title='Garbage Classifier', page_icon='🧹', layout='centered')

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Choose a page", ["Introduction", "Garbage Classification"])

if page == "Introduction":
    st.title('🧹 Garbage Classification System')
    st.markdown("---")
    
    st.header("Welcome to our AI-Powered Garbage Classification System!")
    
    st.markdown("""
    This application uses advanced deep learning techniques to automatically classify different types of garbage 
    from images. Our system can identify and categorize waste into the following classes:
    """)
    
    # Display classification categories
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Recyclable Materials:**
        - 📦 **Cardboard** - Paper-based packaging materials
        - 🥤 **Glass** - Glass bottles and containers
        - 🥫 **Metal** - Metal cans and containers
        - 📄 **Paper** - Paper products and documents
        - 🧴 **Plastic** - Plastic bottles and containers
        """)
    
    with col2:
        st.markdown("""
        **Non-Recyclable:**
        - 🗑️ **Trash** - General waste and non-recyclable items
        """)
    
    st.markdown("---")
    
    st.header("How It Works")
    st.markdown("""
    1. **Upload an Image**: Use the classification page to upload a photo of garbage
    2. **AI Analysis**: Our MobileNetV2-based model analyzes the image
    3. **Instant Results**: Get predictions with confidence scores
    4. **Top-3 Predictions**: See the most likely classifications
    """)
    
    st.markdown("---")
    
    st.header("Technology Stack")
    st.markdown("""
    - **Deep Learning Framework**: TensorFlow/Keras
    - **Model Architecture**: MobileNetV2 with Transfer Learning
    - **Image Processing**: PIL (Python Imaging Library)
    - **Web Interface**: Streamlit
    - **Data Augmentation**: Advanced preprocessing techniques
    """)
    
    st.markdown("---")
    
    st.header("Model Performance")
    st.markdown("""
    Our model has been trained on a comprehensive dataset and fine-tuned for optimal performance:
    - **Transfer Learning**: Leverages pre-trained MobileNetV2 weights
    - **Fine-tuning**: Last 25 layers optimized for garbage classification
    - **Data Augmentation**: Enhanced training with varied image transformations
    - **Early Stopping**: Prevents overfitting with validation monitoring
    """)
    
    st.info("💡 **Tip**: For best results, upload clear, well-lit images of the garbage item against a simple background.")

elif page == "Garbage Classification":
    st.title('Garbage Image Classifier')
    
    @st.cache_resource
    def load_assets():
        model = keras.models.load_model('garbage_classifier.keras')
        with open('class_names.json') as f:
            classes = json.load(f)
        return model, classes

    model, class_names = load_assets()

    uploaded = st.file_uploader('Choose an image', type=['jpg','jpeg','png'])

    IMG_SIZE = (224, 224)

    def preprocess(img: Image.Image):
        img = img.convert('RGB').resize(IMG_SIZE)
        arr = np.array(img).astype('float32')/255.0
        return np.expand_dims(arr, 0)

    if uploaded is not None:
        img = Image.open(uploaded)
        st.image(img, caption='Uploaded Image', width=300)
        
        with st.spinner('Analyzing image...'):
            x = preprocess(img)
            probs = model.predict(x, verbose=0)[0]
            top_idx = np.argsort(probs)[::-1][:3]
            pred_label = class_names[int(top_idx[0])]
            pred_conf = float(probs[top_idx[0]]) * 100.0

        st.subheader(f'Prediction: {pred_label} ({pred_conf:.1f}%)')
        
        # Display results in a more organized way
        st.write('**Top-3 predictions:**')
        for i, idx in enumerate(top_idx):
            confidence = probs[idx] * 100
            st.write(f'{i+1}. **{class_names[int(idx)]}**: {confidence:.1f}%')
            
        # Add a progress bar for the top prediction
        st.progress(pred_conf / 100)
        
    else:
        st.info('📤 Upload an image to get a prediction.')
        st.markdown("""
        **Supported formats:** JPG, JPEG, PNG
        
        **Recommended:** Clear, well-lit images of garbage items
        """)
