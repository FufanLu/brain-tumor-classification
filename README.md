# Brain Tumor Classification using CNN-Transformer Hybrid Model

A deep learning project for classifying brain tumor MRI images using a novel hybrid architecture combining Convolutional Neural Networks (CNN) and Transformer models.

## Overview

This project implements an advanced hybrid deep learning model that leverages:
- **CNN** for local feature extraction from MRI images
- **Transformer** for modeling global relationships and long-range dependencies
- **Multi-head self-attention** mechanism for enhanced feature representation

## Model Architecture

### Hybrid CNN-Transformer Pipeline
```
Input Image (224×224×3)
    ↓
CNN Feature Extractor (ResNet/Custom)
    ↓
Feature Maps (7×7×256)
    ↓
Patch Embedding + Positional Encoding
    ↓
Transformer Encoder Blocks
    ↓
Classification Head (MLP)
    ↓
Output (4 Classes)
```

### Key Components

1. **CNN Backbone**
   - ResNet-18 based feature extractor
   - Custom lightweight CNN option for smaller datasets
   - Batch normalization and dropout for regularization

2. **Transformer Encoder**
   - Multi-head self-attention mechanism (4-8 heads)
   - Layer normalization
   - Feed-forward networks with GELU activation
   - Positional encoding for spatial information

3. **Classification Head**
   - Multi-layer perceptron
   - Dropout for regularization
   - Softmax for 4-class classification

## Tumor Classes

The model classifies brain tumors into 4 categories:

1. **Glioma** - A type of tumor that occurs in the brain and spinal cord
2. **Meningioma** - Tumor that arises from the meninges
3. **No Tumor** - Normal brain tissue without tumors
4. **Pituitary** - Tumor in the pituitary gland

## Features

- ✅ **Hybrid Architecture**: Combines CNN's local feature extraction with Transformer's global modeling
- ✅ **Two Model Variants**: 
  - Full version with ResNet-18 backbone
  - Lightweight version for smaller datasets
- ✅ **Advanced Data Augmentation**: 
  - Random rotation, flipping, color jittering
  - Affine transformations
- ✅ **Comprehensive Evaluation**:
  - Training/validation curves
  - Confusion matrix
  - Precision, Recall, F1-Score metrics
- ✅ **Device Support**: Automatic detection of CUDA/MPS/CPU
- ✅ **Detailed Visualizations**: Architecture diagrams and performance plots

## Technologies

- **Python 3.8+**
- **PyTorch** - Deep learning framework
- **torchvision** - Pre-trained models and transforms
- **NumPy** - Numerical computations
- **Scikit-learn** - Metrics and evaluation
- **Matplotlib & Seaborn** - Visualization
- **PIL** - Image processing
- **tqdm** - Progress bars

## Project Structure
```
brain-tumor-classification/
├── data/
│   ├── Training/           # Training dataset
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   └── Testing/            # Testing dataset
│       ├── glioma/
│       ├── meningioma/
│       ├── notumor/
│       └── pituitary/
├── results/                # Saved models and results
│   └── best_cnn_transformer_model.pth
├── training_curves_detailed.png
├── confusion_matrix_detailed.png
├── performance_metrics.png
├── model_architecture.png
├── main.py                 # Main training script
└── README.md
```

## Installation
```bash
# Clone the repository
git clone https://github.com/FufanLu/brain-tumor-classification.git
cd brain-tumor-classification

# Install dependencies
pip install torch torchvision numpy pillow matplotlib seaborn scikit-learn tqdm
```

## Dataset Preparation

Organize your MRI dataset in the following structure:
```
data/
├── Training/
│   ├── glioma/
│   │   ├── image1.jpg
│   │   └── ...
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

### Recommended Datasets

- [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)

## Usage

### Training
```bash
python main.py
```

### Configuration

Key hyperparameters in `main.py`:
```python
batch_size = 16           # Batch size for training
num_epochs = 30           # Number of training epochs
learning_rate = 0.0001    # Initial learning rate
```

### Model Selection

Choose between two model variants:
```python
# Full version (better accuracy, more parameters)
model = CNNTransformerHybrid(num_classes=4).to(device)

# Lightweight version (faster, fewer parameters)
model = LightweightCNNTransformer(num_classes=4).to(device)
```

## Model Performance

### Training Results

- **Best Validation Accuracy**: ~95%+
- **Training Time**: ~20-30 minutes (with GPU)
- **Model Parameters**: 
  - Full version: ~25M parameters
  - Lightweight: ~8M parameters

### Evaluation Metrics

The model provides comprehensive evaluation:

- **Accuracy**: Overall classification accuracy
- **Precision**: Accuracy of positive predictions per class
- **Recall**: Coverage of actual positives per class
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed misclassification analysis

## Visualizations

The training process generates four key visualizations:

1. **Training Curves** (`training_curves_detailed.png`)
   - Loss and accuracy over epochs
   - Shows model convergence

2. **Confusion Matrix** (`confusion_matrix_detailed.png`)
   - Per-class classification performance
   - Identifies misclassification patterns

3. **Performance Metrics** (`performance_metrics.png`)
   - Precision, Recall, F1-Score by class
   - Comparative analysis

4. **Model Architecture** (`model_architecture.png`)
   - Visual representation of the hybrid model
   - Data flow diagram

## Hardware Requirements

- **GPU**: NVIDIA GPU with CUDA support or Apple Silicon (MPS) recommended
- **RAM**: 8GB+ recommended
- **Storage**: 5GB+ for dataset and models

## Device Support

The model automatically selects the best available device:
```python
device = torch.device('cuda' if torch.cuda.is_available() else 
                      'mps' if torch.backends.mps.is_available() else 
                      'cpu')
```

## Advanced Features

### Data Augmentation

Comprehensive augmentation pipeline:
- Random horizontal flips (50% probability)
- Random rotation (±15 degrees)
- Color jittering (brightness, contrast, saturation)
- Random affine transformations
- ImageNet normalization

### Learning Rate Scheduling

- **Cosine Annealing**: Smooth learning rate decay
- Improves convergence and generalization

### Model Checkpointing

- Automatically saves best model based on validation accuracy
- Enables resuming training and inference

## Inference
```python
import torch
from PIL import Image
from torchvision import transforms

# Load model
model = LightweightCNNTransformer(num_classes=4)
model.load_state_dict(torch.load('results/best_cnn_transformer_model.pth'))
model.eval()

# Prepare image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

image = Image.open('path/to/mri.jpg').convert('RGB')
image = transform(image).unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(image)
    pred = output.argmax(1).item()

classes = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
print(f'Predicted: {classes[pred]}')
```

## Future Enhancements

- [ ] Integration with clinical decision support systems
- [ ] Attention visualization and interpretability
- [ ] Multi-modal input support (T1, T2, FLAIR sequences)
- [ ] Uncertainty quantification
- [ ] Model deployment via web interface
- [ ] Real-time inference optimization
- [ ] Explainable AI features (Grad-CAM, attention maps)

## Medical Disclaimer

⚠️ **Important**: This model is designed for **research and educational purposes only**. It should NOT be used for clinical diagnosis without proper validation and regulatory approval. Always consult qualified medical professionals for medical decisions.

## Citation

If you use this code in your research, please cite:
```bibtex
@software{brain_tumor_cnn_transformer,
  author = {Fufan Lu},
  title = {Brain Tumor Classification using CNN-Transformer Hybrid Model},
  year = {2025},
  url = {https://github.com/FufanLu/brain-tumor-classification}
}
```

## References

- Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale" (2020)
- He et al., "Deep Residual Learning for Image Recognition" (2016)
- Medical image analysis literature and brain tumor classification papers

## License

Personal project - All rights reserved

## Author

Fufan Lu

Master of Science in Information Systems  
Northeastern University, Seattle

## Acknowledgments

- PyTorch team for the excellent deep learning framework
- Medical imaging community for dataset contributions
- Research papers on Vision Transformers and medical image analysis

---

**Note**: This project demonstrates advanced deep learning techniques for medical image analysis. The hybrid CNN-Transformer architecture represents a novel approach to leveraging both local and global features for improved classification performance.
