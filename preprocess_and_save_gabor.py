import torch
from torchvision import datasets, transforms
from NewGaussGaborFunc.NewGaussGaborFunc import ApplyGabor, LoadGaborParams
import os
import numpy as np
import cv2

# Load filter parameters
LoadGaborParams()

# Output directory for the processed Gabor images
output_dir = "./pythonAI/SNN-framework/NewGaussGaborFunc/GaborMNIST"
os.makedirs(output_dir, exist_ok=True)

# Load the MNIST dataset (both train and test)
train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transforms.ToTensor())
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transforms.ToTensor())

# Lists to store processed images and labels
train_images = []
train_labels = []
test_images = []
test_labels = []

print("Processing gabor images...")

def combine_4_gabor(gabor_imgs):
    """
    Combine 4 Gabor-filtered images into a single 28x28 image by placing them in a 2x2 grid.
    After resizing each Gabor image to 14x14, we combine them into a single 28x28 image.
    """
    # Resize each image to 14x14 (reduce from 28x28)
    resized_imgs = [cv2.resize(img.numpy(), (14, 14)) for img in gabor_imgs]

    # Initialize a blank 28x28 image
    combined = np.zeros((28, 28), dtype=np.float32)

    # Place each 14x14 image into one of the 4 quadrants
    combined[0:14, 0:14] = resized_imgs[0]  # Top-left
    combined[0:14, 14:28] = resized_imgs[1]  # Top-right
    combined[14:28, 0:14] = resized_imgs[2]  # Bottom-left
    combined[14:28, 14:28] = resized_imgs[3]  # Bottom-right

    return combined  # Final combined image (28x28)

# Process each image in the training dataset
for i, (img, label) in enumerate(train_dataset):
    img_np = img.squeeze(0).numpy() * 255  # Convert to numpy (28x28)
    img_gabor = []

    for ori in [0, 45, 90, 135]:
        # Apply Gabor filter with different orientations
        filtered = ApplyGabor(img_np, sSigma=3, sOri=ori, strGaborType="Even", sGain=1.0)
        filtered = torch.tensor(filtered, dtype=torch.float32)
        filtered = torch.where(filtered < 0 , 0 , filtered)

        # Normalize the image
        min = torch.min(filtered)
        max = torch.max(filtered)
        filtered = (filtered - min) / (max - min)

        img_gabor.append(filtered)

    # Combine the 4 Gabor images into one single 28x28 image
    combined_img = combine_4_gabor(img_gabor)

    # Convert the combined image into a tensor and append it to the list
    img_tensor = torch.tensor(combined_img, dtype=torch.float32).unsqueeze(0)  # (1, 28, 28)
    train_images.append(img_tensor)
    train_labels.append(label)

    if i % 1000 == 0:
        print(f"{i} processed training images...")

# Process each image in the test dataset (same as training)
for i, (img, label) in enumerate(test_dataset):
    img_np = img.squeeze(0).numpy() * 255  # Convert to numpy (28x28)
    img_gabor = []

    for ori in [0, 45, 90, 135]:
        # Apply Gabor filter with different orientations
        filtered = ApplyGabor(img_np, sSigma=3, sOri=ori, strGaborType="Even", sGain=1.0)
        filtered = torch.tensor(filtered, dtype=torch.float32)
        filtered = torch.where(filtered < 0 , 0 , filtered)

        # Normalize the image
        min = torch.min(filtered)
        max = torch.max(filtered)
        filtered = (filtered - min) / (max - min)

        img_gabor.append(filtered)

    # Combine the 4 Gabor images into one single 28x28 image
    combined_img = combine_4_gabor(img_gabor)

    # Convert the combined image into a tensor and append it to the list
    img_tensor = torch.tensor(combined_img, dtype=torch.float32).unsqueeze(0)  # (1, 28, 28)
    test_images.append(img_tensor)
    test_labels.append(label)

    if i % 1000 == 0:
        print(f"{i} processed test images...")

# Save all processed training and test images
train_images = torch.stack(train_images)  # (N, 1, 28, 28)
train_labels = torch.tensor(train_labels)  # (N,)
test_images = torch.stack(test_images)  # (N, 1, 28, 28)
test_labels = torch.tensor(test_labels)  # (N,)

# Save the images and labels for both train and test
torch.save(train_images, os.path.join(output_dir, "train_images.pt"))
torch.save(train_labels, os.path.join(output_dir, "train_labels.pt"))
torch.save(test_images, os.path.join(output_dir, "test_images.pt"))
torch.save(test_labels, os.path.join(output_dir, "test_labels.pt"))

print("✅ Training and test datasets saved.")