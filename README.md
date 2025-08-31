# Garbage Classification Project

A machine learning project for classifying different types of garbage using deep learning models.

## 🗂️ Project Overview

This project implements a garbage classification system that can identify and categorize different types of waste materials including:
- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

## 🚀 Features

- **Multiple Model Architectures**: EfficientNet, MobileNetV2, and custom CNN models
- **Model Enhancement**: Techniques to improve existing model performance
- **Web Application**: Flask-based web interface for easy classification
- **Training Scripts**: Comprehensive training and evaluation scripts
- **Performance Analysis**: Detailed accuracy improvement strategies

## 📁 Project Structure

```
project_4/
├── app.py                          # Main Flask web application
├── enhanced_app.py                 # Enhanced version of the web app
├── garbage_classification.ipynb    # Main Jupyter notebook
├── enhanced_training_cells.py      # Enhanced training implementation
├── train_improved_model.py         # Improved model training script
├── enhance_existing_model.py       # Model enhancement utilities
├── improved_model.py               # Improved model architecture
├── test_current_model.py           # Model testing script
├── class_names.json                # Class labels configuration
├── accuracy_improvement_strategy.md # Strategy documentation
└── README.md                       # This file
```

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd project_4
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install tensorflow keras opencv-python flask pillow numpy pandas matplotlib seaborn
   ```

## 🚀 Usage

### Web Application
```bash
python app.py
```
Open your browser and navigate to `http://localhost:5000`

### Jupyter Notebook
```bash
jupyter notebook garbage_classification.ipynb
```

### Training Models
```bash
python train_improved_model.py
```

## 📊 Model Performance

The project includes multiple enhanced models with improved validation accuracy:
- **Base Model**: Initial garbage classifier
- **Enhanced Models**: Improved versions with better performance
- **EfficientNet**: Optimized architecture for classification tasks
- **MobileNetV2**: Lightweight model suitable for mobile applications

## 🔧 Model Enhancement

The project implements various techniques to improve model performance:
- Data augmentation
- Transfer learning
- Hyperparameter tuning
- Architecture optimization

## 📈 Results

Models show significant improvement in validation accuracy:
- Base model accuracy improved through enhancement techniques
- EfficientNet and MobileNetV2 implementations
- Comprehensive evaluation metrics

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 👨‍💻 Author

Your Name - [Your GitHub Profile]

## 🙏 Acknowledgments

- TensorFlow and Keras for deep learning capabilities
- OpenCV for image processing
- Flask for web application framework
- The open-source community for inspiration and resources
