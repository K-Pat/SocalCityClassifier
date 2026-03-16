"""Example prediction code for the DSC 140B SoCalGuessr project.

This file is paired with `train.py`, which trains a model and saves its weights to
`model.pt`. This file loads the saved model and uses it to make predictions on the test
set.

The autograder will call the `predict` function defined below. You are free to change
the implementation, but the function signature must stay the same: it must accept a path
to a directory of test images and return a dictionary mapping each filename to a
predicted label as a string (e.g. "Los_Angeles").

"""

import pathlib

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image


# these must match the values used during training in train.py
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

# when we trained the model, we resized all images to this size before feeding them into
# the model. We need to do the same thing here, since the model's weights were trained
# on images of this size.
IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224


def load_and_transform_image(path):
    """Load an image from disk and apply the same transforms used during training.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a .jpg image file.

    Returns
    -------
    torch.Tensor
        A tensor of shape (1, 3, IMAGE_WIDTH, IMAGE_HEIGHT) ready to be fed into
        the model.

    """
    image = Image.open(path).convert("RGB")
    pipeline = transforms.Compose(
        [
            transforms.Resize((IMAGE_WIDTH, IMAGE_HEIGHT)),
            transforms.ToTensor(),
        ]
    )
    return pipeline(image).unsqueeze(0)  # add batch dimension


# we must re-define the model architecture here in order to load the saved weights.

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


def predict(image_path):
    """Load the saved model and predict a label for every image in `image_path`.

    Parameters
    ----------
    image_path : str or pathlib.Path
        Path to a directory containing .jpg test images.

    Returns
    -------
    dict[str, str]
        A dictionary mapping each image filename (e.g. "00001.jpg") to a predicted
        class label (e.g. "Los_Angeles").

    """
    image_path = pathlib.Path(image_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Step 1) load the trained model.
    model = CityClassifier(num_classes=len(CLASSES))
    model.load_state_dict(torch.load("model.pt", map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    # Step 2) run prediction on every test image.
    predictions = {}
    with torch.no_grad():
        for path in sorted(image_path.glob("*.jpg")):
            image = load_and_transform_image(path)
            image = image.to(device)
            output = model(image)
            predicted_index = output.argmax(dim=1).item()
            predictions[path.name] = CLASSES[predicted_index]

    return predictions


if __name__ == "__main__":
    preds = predict("./testdata")
    print("Predictions:")
    for filename, label in sorted(preds.items()):
        print(f"{filename}: {label}")
