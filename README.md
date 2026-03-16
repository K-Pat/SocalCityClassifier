# SoCalGuessr Project

This project implements a neural network model to classify Google Street View images into 6 Southern California cities: Anaheim, Bakersfield, Los Angeles, Riverside, SLO, and San Diego.

## Project Structure

- `train.py` - Training script with ResNet18-based model
- `predict.py` - Prediction script (used by Gradescope autograder)
- `analyze_model.py` - Script to analyze model architecture details
- `generate_report_sections.py` - Helper to generate report sections
- `report_template.md` - Template for the project report
- `data/` - Training images directory
- `data.zip` - Compressed training data

## Setup

The project requires:
- Python 3.x
- PyTorch
- torchvision
- PIL/Pillow
- matplotlib (for training curves)
- numpy

These should be available on Gradescope servers. For local development, install with:
```bash
pip install torch torchvision pillow matplotlib numpy
```

## Usage

### Training the Model

1. Ensure training data is extracted in the `data/` directory
2. Run the training script:
```bash
python train.py
```

The training script will:
- Load and preprocess images with data augmentation
- Train a ResNet18-based model using transfer learning
- Save the best model to `model.pt` based on validation accuracy
- Generate `training_curves.png` with training/validation metrics
- Save training info to `training_info.json`

### Making Predictions

The `predict.py` file contains the `predict()` function that will be called by the Gradescope autograder. To test locally:

```python
from predict import predict
predictions = predict("./testdata")  # Path to test images directory
```

### Analyzing Model Architecture

After training, get detailed model information:
```bash
python analyze_model.py
```

This will print:
- Total number of parameters
- Model structure
- Layer breakdown
- Estimated model size

## Model Architecture

The model uses **ResNet18** with transfer learning:
- Pre-trained on ImageNet
- Fine-tuned for 6-class city classification
- Input: 224×224 RGB images
- Output: 6-dimensional logit vector

### Key Features:
- Data augmentation (random crops, flips, color jitter)
- Early stopping to prevent overfitting
- Learning rate scheduling
- Dropout regularization (0.5) in classification head

## Submission

For Gradescope submission:

1. **Model files**: Create a zip file containing:
   - `predict.py`
   - `model.pt` (trained model weights)
   
   **Important**: The zip file should extract directly (not into a subdirectory). The total size must be < 50MB.

2. **Report**: Submit a PDF or document with:
   - Human Baseline section (accuracy + confusion matrix screenshot)
   - Final Model Architecture section
   - Training Procedure section (with training curve plot)

## Model Constraints

- Model + weights file size: < 50MB
- Runtime: < 10 minutes
- RAM usage: < 6GB

## Expected Performance

- Baseline (logistic regression): ~60% accuracy
- Target: ≥70% accuracy (required for full credit)
- This ResNet18 model should achieve 75-85%+ accuracy with proper training

## Report Generation

After training:
1. Complete the Human Baseline section manually by playing the game
2. Run `python analyze_model.py` to get parameter counts
3. Update `report_template.md` with actual values from `training_info.json`
4. Include `training_curves.png` in your report
5. Convert to PDF for submission

## Notes

- The model uses ImageNet normalization statistics
- Training and validation transforms must match between train.py and predict.py
- Early stopping saves the best model based on validation accuracy
- The model is designed to work on CPU or GPU (automatically detects)
