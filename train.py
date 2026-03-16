"""Example code for the DSC 140B SoCalGuessr project.

This example code trains a CNN model on the training images. It
is not meant to be a strong baseline -- it's just an example that shows you how to load
the data and how to export the model's weights.

This file is paired with `predict.py`, which loads the saved model and uses it to make
predictions on the test set.

Your training code does not *need* to look like this file, and you are allowed to use
any model and training procedure you'd like. However, you *can* use this file as a
starting point if you want.

"""

import pathlib
import time
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from PIL import Image


# configuration ------------------------------------------------------------------------

# the path to the directory containing the training data
TRAIN_DIR = pathlib.Path("./data")

# the six classes of cities in our dataset
CLASSES = sorted(
    [
        "Anaheim",
        "Bakersfield",
        "Los_Angeles",
        "Riverside",
        "SLO",
        "San_Diego",
    ]
)

# we will later use this to convert a string class (like "Los_Angeles") to a numerical
# label (like 2), since PyTorch models work with numerical labels rather than strings.
CLASS_TO_NUMBER = {name: i for i, name in enumerate(CLASSES)}

# we'll resize all images to this size before feeding them into the model smaller image
# sizes means fewer parameters and therefore faster training, but also less information
# for the model to learn from
IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 30
PATIENCE = 5  # Early stopping patience

# the percentage of the training data to set aside as a validation set.
VALIDATION_FRACTION = 0.2


# dataset ------------------------------------------------------------------------------

class SoCalDataset(Dataset):
    """Loads images from the training set."""

    def __init__(self, root, transform=None):
        self.root = pathlib.Path(root)
        self.transform = transform
        self.samples = []  # list of (path, label_index)

        # this determines the class label of an image based on its filename.
        for path in sorted(self.root.glob("*.jpg")):
            label = path.name.rsplit("-", 1)[0]
            self.samples.append((path, CLASS_TO_NUMBER[label]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# dataset wrapper ----------------------------------------------------------------------

# this is a custom dataset wrapper that applies transforms to a subset of a dataset.
# it is needed to apply different transforms to training and validation sets.

class TransformSubset(Dataset):
    """Wrapper to apply transforms to a subset of a dataset."""
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        image, label = self.dataset[actual_idx]
        if self.transform:
            image = self.transform(image)
        return image, label


# model --------------------------------------------------------------------------------

# this is a simple CNN model. It consists of convolutional layers followed by
# fully connected layers that output class scores.

# when you're defining your own model, this is the part of the code that you'll likely
# change the most

class CityClassifier(nn.Module):
    """A CNN model for city classification."""
    
    def __init__(self, num_classes=6):
        super().__init__()
        # First convolutional block
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        # Second convolutional block
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Third convolutional block
        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)
        self.conv6 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # Fourth convolutional block
        self.conv7 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(256)
        self.conv8 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        # Fully connected layers
        self.flatten = nn.Flatten()
        # After 4 max pools of 2x2, image size is 224/16 = 14x14
        self.fc1 = nn.Linear(256 * 14 * 14, 512)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(256, num_classes)
    
    def forward(self, x):
        # First block
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        
        # Second block
        x = torch.relu(self.bn3(self.conv3(x)))
        x = torch.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        
        # Third block
        x = torch.relu(self.bn5(self.conv5(x)))
        x = torch.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        
        # Fourth block
        x = torch.relu(self.bn7(self.conv7(x)))
        x = torch.relu(self.bn8(self.conv8(x)))
        x = self.pool4(x)
        
        # Fully connected layers
        x = self.flatten(x)
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        
        return x


# training -----------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("DEBUG: Starting main() function")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DEBUG: Using device: {device}")
    
    # Step 1) define transformations on the images. Here we resize the images and
    # convert them to tensors.
    print("DEBUG: Creating transforms...")
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_WIDTH, IMAGE_HEIGHT)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
    ])
    
    # No augmentation for validation
    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_WIDTH, IMAGE_HEIGHT)),
        transforms.ToTensor(),
    ])
    print("DEBUG: Transforms created successfully")

    # Step 2) split the data into a train set and a validation set, and create data
    # loaders for each. See DSC 80 for why doing this is important!
    print("DEBUG: Loading dataset...")
    print(f"DEBUG: TRAIN_DIR = {TRAIN_DIR}")
    full_dataset = SoCalDataset(TRAIN_DIR, transform=None)
    print(f"DEBUG: Dataset loaded. Total images: {len(full_dataset)}")
    
    dataset_size = len(full_dataset)
    val_size = int(dataset_size * VALIDATION_FRACTION)
    train_size = dataset_size - val_size
    print(f"DEBUG: Splitting data - Train: {train_size}, Val: {val_size}")
    
    train_indices, val_indices = random_split(
        range(dataset_size), [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    print("DEBUG: Data split completed")
    
    # Create datasets with appropriate transforms
    print("DEBUG: Creating train and validation datasets with transforms...")
    train_dataset = TransformSubset(full_dataset, train_indices, train_transform)
    val_dataset = TransformSubset(full_dataset, val_indices, val_transform)
    print(f"DEBUG: Train dataset size: {len(train_dataset)}, Val dataset size: {len(val_dataset)}")
    
    print("DEBUG: Creating DataLoaders...")
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"DEBUG: DataLoaders created. Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Step 3) define the model, loss function, and optimizer. The model is a CNN
    # model defined above. The loss function is cross-entropy loss,
    # which is commonly used for multi-class classification problems. The optimizer is
    # Adam.

    print("DEBUG: Creating model...")
    model = CityClassifier(num_classes=len(CLASSES))
    print("DEBUG: Model created, moving to device...")
    model = model.to(device)
    print("DEBUG: Model moved to device")
    
    # Count parameters
    print("DEBUG: Counting parameters...")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("DEBUG: Creating loss function and optimizer...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)
    print("DEBUG: Loss function and optimizer created")

    # Step 4) training loop with early stopping
    print("DEBUG: Initializing training variables...")
    best_val_accuracy = 0.0
    patience_counter = 0
    train_losses = []
    train_accuracies = []
    val_accuracies = []
    
    start_time = time.time()
    print(f"DEBUG: Starting training loop. Total epochs: {EPOCHS}")
    print("=" * 60)
    
    for epoch in range(EPOCHS):
        print(f"\nDEBUG: Starting Epoch {epoch + 1}/{EPOCHS}")
        # Training phase
        print("DEBUG: Setting model to training mode...")
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        print(f"DEBUG: Starting training loop. Total batches: {len(train_loader)}")
        batch_start_time = time.time()
        for batch_idx, (images, labels) in enumerate(train_loader):
            if batch_idx == 0:
                print(f"DEBUG: First batch loaded. Image shape: {images.shape}, Labels shape: {labels.shape}")
            
            images, labels = images.to(device), labels.to(device)
            
            if batch_idx == 0:
                print("DEBUG: Images moved to device, starting forward pass...")
            
            optimizer.zero_grad()
            outputs = model(images)
            
            if batch_idx == 0:
                print(f"DEBUG: Forward pass completed. Output shape: {outputs.shape}")
            
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            if batch_idx == 0:
                print("DEBUG: Backward pass and optimizer step completed")
            
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += images.size(0)
            
            # Print progress every 10 batches
            if (batch_idx + 1) % 10 == 0:
                elapsed = time.time() - batch_start_time
                print(f"DEBUG: Batch {batch_idx + 1}/{len(train_loader)} completed. Loss: {loss.item():.4f}, Time: {elapsed:.2f}s")
            
            # Print progress every batch for first 5 batches
            elif batch_idx < 5:
                elapsed = time.time() - batch_start_time
                print(f"DEBUG: Batch {batch_idx + 1}/{len(train_loader)} completed. Loss: {loss.item():.4f}, Time: {elapsed:.2f}s")
        
        print(f"DEBUG: Training phase completed. Processed {total} images")
        
        avg_loss = total_loss / total
        train_accuracy = correct / total
        train_losses.append(avg_loss)
        train_accuracies.append(train_accuracy)
        print(f"DEBUG: Training metrics - Loss: {avg_loss:.4f}, Accuracy: {train_accuracy:.4f}")
        
        # Validation phase
        print("DEBUG: Starting validation phase...")
        model.eval()
        val_correct = 0
        val_total = 0
        val_batch_start = time.time()
        with torch.no_grad():
            print(f"DEBUG: Validation batches: {len(val_loader)}")
            for val_batch_idx, (images, labels) in enumerate(val_loader):
                if val_batch_idx == 0:
                    print("DEBUG: First validation batch loaded")
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
                val_total += images.size(0)
                
                if (val_batch_idx + 1) % 10 == 0:
                    print(f"DEBUG: Validation batch {val_batch_idx + 1}/{len(val_loader)} completed")
        
        print(f"DEBUG: Validation completed. Processed {val_total} images")
        
        val_accuracy = val_correct / val_total
        val_accuracies.append(val_accuracy)
        
        # Learning rate scheduling
        scheduler.step(val_accuracy)
        
        print(
            f"Epoch {epoch + 1}/{EPOCHS}  "
            f"loss: {avg_loss:.4f}  "
            f"train_acc: {train_accuracy:.4f}  "
            f"val_acc: {val_accuracy:.4f}"
        )
        
        # Early stopping and model saving
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            patience_counter = 0
            torch.save(model.state_dict(), "model.pt")
            print(f"  -> New best model saved! (val_acc: {best_val_accuracy:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch + 1}")
                break
    
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time/60:.2f} minutes")
    print(f"Best validation accuracy: {best_val_accuracy:.4f}")
    
    # Save training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Training Accuracy')
    plt.plot(val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
    print("Training curves saved to training_curves.png")
    
    # Save training info for report
    training_info = {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'best_val_accuracy': best_val_accuracy,
        'training_time_minutes': training_time / 60,
        'epochs_trained': len(train_losses),
        'final_train_accuracy': train_accuracies[-1] if train_accuracies else 0,
        'final_val_accuracy': val_accuracies[-1] if val_accuracies else 0
    }
    
    import json
    with open('training_info.json', 'w') as f:
        json.dump(training_info, f, indent=2)
    print("Training info saved to training_info.json")


if __name__ == "__main__":
    main()
