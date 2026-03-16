# SoCalGuessr Project Report

## 1. Human Baseline

[To be completed manually]
- Play the game at https://eldridgejm.github.io/SoCalGuessr/
- Record your accuracy: [Your accuracy here]
- Include a screenshot of the confusion matrix below:

![Confusion Matrix](confusion_matrix_screenshot.png)

---


## 2. Final Model Architecture

The final model is based on ResNet18, a pre-trained convolutional neural network architecture. 
The model uses transfer learning, starting with weights pre-trained on ImageNet and fine-tuning 
them for the city classification task.

### Architecture Details:

**Number of Hidden Layers:**
- The ResNet18 backbone consists of multiple convolutional layers organized into blocks:
  - Conv1: Initial 7×7 convolutional layer (64 channels)
  - Layer1: 2 BasicBlocks (64 channels each)
  - Layer2: 2 BasicBlocks (128 channels each)  
  - Layer3: 2 BasicBlocks (256 channels each)
  - Layer4: 2 BasicBlocks (512 channels each)
- Classification head:
  - Dropout layer (p=0.5)
  - Fully connected layer: 512 → 6 (number of cities)

**Number of Parameters:**
- Total parameters: [Will be filled after training - run `python analyze_model.py`]
- Trainable parameters: [Will be filled after training]

**Activation Functions:**
- ReLU (Rectified Linear Unit): Used throughout the ResNet18 backbone after convolutional and batch normalization layers
- No activation function in the final fully connected layer (raw logits are used with CrossEntropyLoss)

**Input/Output:**
- Input: RGB images resized to 224×224 pixels
- Output: 6-dimensional logit vector (one value per city class)


---


## 3. Training Procedure

### Training Algorithm:
Adam optimizer with learning rate scheduling (ReduceLROnPlateau)

### Loss Function:
CrossEntropyLoss (standard for multi-class classification)

### Training Time:
[Will be filled from training_info.json after training completes]

### Training Curve:
A plot showing training loss and accuracy over epochs is saved as `training_curves.png`. 
The plot includes:
- Training loss vs. epoch
- Training accuracy vs. epoch  
- Validation accuracy vs. epoch

### Additional Training Details:
- Batch size: 32
- Initial learning rate: 1e-4
- Weight decay: 1e-4
- Early stopping patience: 5 epochs
- Learning rate reduction patience: 3 epochs
- Data augmentation: Random crops, horizontal flips, color jitter
- Image normalization: ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


---

## Notes:
- After training, run `python analyze_model.py` to get exact parameter counts
- After training, the training_info.json file will contain actual training time
- Include the training_curves.png plot in your report
