#!/usr/bin/env python
# coding: utf-8

# # Semantic Segmentation of Drone Aerial Images using Deep Learning Models
# 
# In this notebook we will present an implmentation of a deep learning model for semantic segmentation of drone aerial images. The dataset used is the [Semantic Drone Dataset](https://www.tugraz.at/index.php?id=22387) which contains images of urban areas taken from drones.
# 
# Enrico Maria Aldorasi, Emanuele Frasca

# # Environment Setup
# 
# In this section, we will set up the environment for the project and define the necessary constants and paths.

# ## Libraries Installation
# 
# This cell is used to install required libraries on your environment excluding the most used ones.

# In[ ]:


get_ipython().system('pip install kaggle -q')
get_ipython().system('pip install gradio -q')
get_ipython().system('pip install segmentation_models_pytorch -q')
get_ipython().system('pip install scikit-learn -q')


# ## Libraries loading

# In[2]:


print("Importing libraries...")
import os
import random
import shutil
import torch
import gc
import ssl
try:
    import kaggle
except:
    print("Kaggle API not detected in user environment. Set the Kaggle API key and username in the cell above.")

import pandas as pd
import numpy as np
import gradio as gr
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

import torch.nn as nn
import torch.optim as optim

from PIL import Image
from tqdm.notebook import tqdm
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import train_test_split
print("Finished Importing")


# ## Constants definition

# In[3]:


# PARAMETERS DEFINITION

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

torch.set_printoptions(edgeitems=10)                                    # Set how many elements do the print(tensor) show
ssl._create_default_https_context = ssl._create_unverified_context      # Set ssl context as unverified to avoid SSL errors
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # Set compute device to GPU if available, else to CPU

resize_images = False                                                    # Set to True if you want to resize the images to the specified dimensions
download_dataset_from_kaggle = False                                     # Set to True if you want to download the dataset from Kaggle API required
resize_dimensions = (512, 512)                                           # Set the dimensions to resize the images to


# Set Kaggle API key and username
os.environ['KAGGLE_USERNAME'] = 'emanuelefrasca'
os.environ['KAGGLE_KEY'] = '1f63bdaaf70e2b4a8995867d78a23d82'

if download_dataset_from_kaggle:
    print("Downloading dataset from Kaggle...")
    os.system('kaggle datasets download -d bulentsiyah/semantic-drone-dataset -p "kaggle/input/"')
    print("Finished Downloading")

    print("Unzipping dataset...")
    shutil.unpack_archive("kaggle/input/semantic-drone-dataset.zip", "kaggle/input/semantic-drone-dataset")
    print("Finished Unzipping")


# PATHS DEFINITION

# Original dataset paths of (6000x4000 images)
original_images_path = "kaggle/input/semantic-drone-dataset/dataset/semantic_drone_dataset/original_images"
original_segmentated_rgb_images_path = "kaggle/input/semantic-drone-dataset/RGB_color_image_masks/RGB_color_image_masks"
original_segmentated_images_path = "kaggle/input/semantic-drone-dataset/dataset/semantic_drone_dataset/label_images_semantic"

# Reduced size dataset paths (512x512 images)
reduced_images_path = "kaggle/working/original_images"
reduced_segmentated_rgb_images_path = "kaggle/working/segmentated_rgb_images"
reduced_segmentated_images_path = "kaggle/working/segmentated_images"

# CSV file path of images pairs
class_dict_path = "kaggle/input/semantic-drone-dataset/class_dict_seg.csv"


# # Data Preprocessing
# In this section, we will prepare the dataset for the semantic segmentation task. We will load the dataset, preprocess the images, and split the dataset into training and validation sets.

# ## Resize Dataset Images Function

# In[4]:


# Function to resize a single image
def resize_image(input_output_path_tuple, new_width, new_height, interpolation=Image.LANCZOS):
    input_path, output_path = input_output_path_tuple
    # If the file is an image
    if os.path.isfile(input_path) and input_path.lower().endswith(('.png', '.jpg', '.jpeg')):
        # Open and resize the image
        with Image.open(input_path) as img:
            resized_img = img.resize((new_width, new_height), interpolation)
            resized_img.save(output_path)
    else:
        print(f"Skipped {input_path} as it is not an image.")

# Function to resize all images in a folder
def resize_images_in_folder(input_folder, output_folder, new_width, new_height, interpolation=Image.NEAREST):
    # Create output folder
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # List of input and output paths
    input_output_paths = [(os.path.join(input_folder, filename), os.path.join(output_folder, filename)) for filename in os.listdir(input_folder)]

    # Use ThreadPoolExecutor to parallelize the resizing process
    with ThreadPoolExecutor() as executor:
        list(tqdm(executor.map(lambda p: resize_image(p, new_width, new_height, interpolation), input_output_paths), total=len(input_output_paths)))

# Resize images if needed
if resize_images:
    print("Resizing original images...")
    resize_images_in_folder(original_images_path, "kaggle/working/original_images", resize_dimensions[0], resize_dimensions[1], Image.NEAREST)
    print("Resizing rgb segmented images...")
    resize_images_in_folder(original_segmentated_rgb_images_path, "kaggle/working/segmentated_rgb_images", resize_dimensions[0], resize_dimensions[1], Image.NEAREST)
    print("Resizing grayscale segmented images...")
    resize_images_in_folder(original_segmentated_images_path, "kaggle/working/segmentated_images", resize_dimensions[0], resize_dimensions[1], Image.NEAREST)

    # Create a zip archive of the resized images
    shutil.make_archive("resized_images", 'zip', "kaggle/working/")


# ## Load Dataset Paths using Pandas DataFrame

# In[5]:


# Create df dataset from the original images folder and the segmented images folder
def create_dataset_and_load_class_dict(original_images_path, segmented_images_path, segmented_rgb_images_path, class_dict_path):
    df = pd.DataFrame(columns=["image_path", "label_path", "rgb_label_path"])

    row_list = []
    for root, dirs, files in os.walk(original_images_path):
        for file in files:
            if file.endswith((".jpg", ".png")):
                # Create a dictionary with the image path and the label path
                image_path = os.path.join(original_images_path, file)
                label_file = file.replace(".jpg", ".png")
                label_path = os.path.join(segmented_images_path, label_file)
                rgb_label_path = os.path.join(segmented_rgb_images_path, label_file)

                row_list.append({"image_path": image_path, "label_path": label_path, "rgb_label_path": rgb_label_path})

    df = pd.DataFrame(row_list)

    # Load classes dictionary
    df_classes = pd.read_csv(class_dict_path)

    return df, df_classes

# Create dataframe of images paths
df, df_classes = create_dataset_and_load_class_dict(reduced_images_path, reduced_segmentated_images_path, reduced_segmentated_rgb_images_path, class_dict_path)

# Display the first few rows of the dataframe
print("Dataset DataFrame:")
display(df.head())

# Display class dictionary
#print("\nClasses Dictionary:")
#display(df_classes)


# ## Original Dataset Samples Visualization

# In[6]:


# Display some sample images and labels directly from the original dataset
def display_samples(dataframe, column, num_samples=5, title="Samples"):
    list_len = []
    plt.figure(figsize=(20, 10))
    for i in range(num_samples):
        plt.subplot(1, num_samples, i+1)
        img = Image.open(dataframe[column][i])
        #print(np.array(img))
        list_len.append(len(np.unique(img)))
        plt.imshow(img, cmap="gray",  vmin=0, vmax=23)
        plt.axis('off')
    #plt.title(title)
    #print(max(list_len))
    plt.show()

# Display sample images
display_samples(df, 'image_path', title="Sample Images")
# Display sample RGB labels
display_samples(df, 'rgb_label_path', title="Sample RGB Labels")
# Display sample labels
display_samples(df, 'label_path', title="Sample Labels")


# ## Dataset Class Definition

# In[7]:


# Create Dataset class
class DroneDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        image_path = self.df.iloc[idx, 0]
        label_path = self.df.iloc[idx, 1]

        image = Image.open(image_path)
        label = Image.open(label_path)

        if self.transform:
            image, label = self.transform(image, label)

        label = (1 + (label - label.min()) * (23 - 1) / (label.max() - label.min())).long()

        return image, label


# ## Data Augmentation Function

# In[8]:


# Data augmentation class
class CombinedTransform:
    def __init__(self, augment=True, mean=None, std=None):
        self.augment = augment
        self.mean = mean
        self.std = std

    def __call__(self, image, mask):
        if self.augment:
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
            if random.random() > 0.5:
                angle = random.uniform(-30, 30)
                image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.NEAREST)
                mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)
            if random.random() > 0.5:
                image = TF.adjust_brightness(image, brightness_factor=random.uniform(0.7, 1.3))
            if random.random() > 0.5:
                image = TF.adjust_contrast(image, contrast_factor=random.uniform(0.7, 1.3))


        if not self.augment:
            image = TF.resize(image, (512, 512), interpolation=TF.InterpolationMode.NEAREST)
            mask = TF.resize(mask, (512, 512), interpolation=TF.InterpolationMode.NEAREST)

            image = TF.to_tensor(image).float()
            mask = TF.to_tensor(mask).float()

            if self.mean is not None and self.std is not None:
                image = TF.normalize(image, mean=self.mean, std=self.std)

            return image, mask

        image = TF.resize(image, (512, 512), interpolation=TF.InterpolationMode.NEAREST)
        mask = TF.resize(mask, (512, 512), interpolation=TF.InterpolationMode.NEAREST)

        image = TF.to_tensor(image).float()
        mask = TF.to_tensor(mask).float()

        if self.mean is not None and self.std is not None:
            image = TF.normalize(image, mean=self.mean, std=self.std)

        return image, mask


# ## Mean and Standard Deviation Calculation

# In[9]:


# Compute mean and standard deviation on original dataset
def compute_mean_std(train_df, dataset_class, transform_class, batch_size=16):
    # Use the transformation without augmentation and normalization
    original_transform = transform_class(augment=False, mean=None, std=None)
    original_dataset = dataset_class(train_df, transform=original_transform)
    original_dataloader = DataLoader(original_dataset, batch_size=batch_size, shuffle=False)

    mean = torch.zeros(3)
    std = torch.zeros(3)
    n_samples = 0

    for images, _ in original_dataloader:
        images = images.float()  # Ensure the images are in float type
        batch_samples = images.size(0)  # batch size (the last batch can have smaller size)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        n_samples += batch_samples
        break

    mean /= n_samples
    std /= n_samples

    return mean, std


# ## Dataset split

# In[27]:


# Split the dataset dataframe into train, validation, and test sets
train_df, test_df = train_test_split(df, test_size=0.1)
train_df, val_df = train_test_split(train_df, test_size=0.1)
print("Train size:", len(train_df))
print("Validation size:", len(val_df))
print("Test size:", len(test_df))

# Compute mean and std
mean, std = compute_mean_std(train_df, DroneDataset, CombinedTransform)
print(f'Mean: {mean}, Std: {std}')

#Define the transformation with augmentation and normalization
train_transform = CombinedTransform(augment=True, mean=mean, std=std)
val_test_transform = CombinedTransform(augment=False, mean=mean, std=std)

# Create datasets
train_dataset = DroneDataset(train_df, transform=train_transform)
val_dataset = DroneDataset(val_df, transform=val_test_transform)
test_dataset = DroneDataset(test_df, transform=val_test_transform)

# Create dataloaders
batch_size = 4
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)


# ## Modified Dataset Samples Visualization
# 
# This code is used to visualize some samples of the modified dataset after the data augmentation process.

# In[28]:


def denormalize_image(image, mean, std):
    # Ensure mean and std are numpy arrays
    mean = np.array(mean)
    std = np.array(std)

    # Denormalize the image
    image = image * std + mean

    # Clip the image to the valid range [0, 255] and normalize to [0, 1] for display
    image = np.clip(image, 0, 1)

    return image

# Displays images from the da
def display_samples_from_dataloader(dataloader, num_samples=30, mean=None, std=None):
    # Retrieve a batch of data
    for images, masks in dataloader:

        # Select a subset of samples
        images = images[:num_samples]
        masks = masks[:num_samples]

        # Create a subplot
        fig, axs = plt.subplots(num_samples, 2, figsize=(10, num_samples * 5))

        for i in range(num_samples):
            # Convert tensor to numpy for visualization
            image = images[i].permute(1, 2, 0).numpy()
            mask = masks[i].permute(1, 2, 0).numpy()

            #print(max(np.unique(mask)))


            # Denormalize image if necessary
            if mean is not None and std is not None:
                image = denormalize_image(image, mean, std)

            # Display the image
            axs[i, 0].imshow(image)
            axs[i, 0].set_title("Image")
            axs[i, 0].axis('off')

            # Display the mask
            axs[i, 1].imshow(mask,  vmin=0, vmax=23)
            axs[i, 1].set_title("Mask")
            axs[i, 1].axis('off')

        plt.tight_layout()
        plt.show()
        break

display_samples_from_dataloader(train_dataloader, num_samples=3, mean=mean, std=std)


# # Models Definition

# ## Model 1 - FCN (Fully Convolutional Network)

# In[29]:


class SimpleFCN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleFCN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            #nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            #nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            #nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1),
            #nn.BatchNorm2d(num_classes),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# # Model Training
# 
# In this section, we will train the models on the given dataset.

# ## Trainer Class

# In[31]:


class Trainer:
    def __init__(self, model, train_dataloader, val_dataloader, test_dataloader, lr, patience=20, num_classes=24):
        # Dataloaders
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader

        # Device, model, optimizer, criterion
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr)
        self.criterion = smp.losses.JaccardLoss(mode='multiclass')
        #self.criterion = nn.CrossEntropyLoss()

        # Early stopping
        self.patience = patience
        self.best_val_loss = float('inf')
        self.epochs_no_improve = 0
        self.num_classes = num_classes
        self.best_model_state = None

        # Store metrics for plotting
        self.epoch = 0
        self.train_losses = []
        self.val_losses = []
        self.pixel_accuracies = []
        self.mean_iou_scores = []
        self.class_iou_scores = []
        
        self.lr = lr

    def train(self, epochs):
        gc.collect()
        torch.cuda.empty_cache()

        for epoch in range(epochs):
            self.model.train()

            self.epoch += 1
            running_loss = 0

            for i, (images, labels) in tqdm(enumerate(self.train_dataloader), total=len(self.train_dataloader)):
                images = images.to(self.device)
                labels = labels.to(self.device).squeeze(1).long()

                self.optimizer.zero_grad()

                outputs = self.model(images)

                loss = self.criterion(outputs, labels)
                loss.backward()

                self.optimizer.step()

                running_loss += loss.item()

            # Append train loss
            self.train_losses.append(running_loss / len(self.train_dataloader))

            # Calculate validation loss and metrics
            val_loss, val_pixel_acc, val_mean_iou, class_iou = self.evaluate(self.val_dataloader)
            self.val_losses.append(val_loss)
            self.pixel_accuracies.append(val_pixel_acc)
            self.mean_iou_scores.append(val_mean_iou)
            self.class_iou_scores.append(class_iou)

            # Print metrics
            print(f"Epoch {self.epoch} - Train Loss: {self.train_losses[-1]}, Validation Loss: {val_loss}, "
                  f"Pixel-wise Accuracy: {val_pixel_acc}, Mean IoU: {val_mean_iou}")

            #if epoch % 15 == 0 and epoch != 0:
            #    self.plot_metrics(epoch+1)

            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.epochs_no_improve = 0
                self.best_model_state = self.model.state_dict()
            else:
                self.epochs_no_improve += 1
                print(f"Validation loss has not improved for {self.epochs_no_improve} epochs")
                if self.epochs_no_improve == self.patience:
                    print("Early stopping!")
                    break

        # Load best model state
        self.model.load_state_dict(self.best_model_state)
        self.plot_metrics()

    def evaluate(self, dataloader):
        self.model.eval()

        running_loss, total_correct_pixels, total_pixels = 0, 0, 0
        intersection = torch.zeros(self.num_classes)
        union = torch.zeros(self.num_classes)

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device).squeeze(1).long()

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item()

                # Calculate pixel-wise accuracy
                _, predicted = torch.max(outputs, 1)
                total_correct_pixels += (predicted == labels).sum().item()
                total_pixels += labels.numel()

                # Calculate IoU
                for cls in range(self.num_classes):
                    class_labels = (labels == cls)
                    class_preds = (predicted == cls)
                    intersection[cls] += torch.logical_and(class_labels, class_preds).sum().item()
                    union[cls] += torch.logical_or(class_labels, class_preds).sum().item()

        loss = running_loss / len(dataloader)
        pixel_accuracy = total_correct_pixels / total_pixels

        # Handle division by zero for IoU calculation
        union[union == 0] = 1
        class_iou = intersection / union
        mean_iou = torch.mean(class_iou).item()

        return loss, pixel_accuracy, mean_iou, class_iou

    def test(self):
        test_loss, test_pixel_acc, test_mean_iou, class_iou = self.evaluate(self.test_dataloader)

        print(f"Test Loss: {test_loss}")
        print(f"Pixel-wise Accuracy: {test_pixel_acc}")
        print(f"Mean IoU: {test_mean_iou}")
        for cls in range(self.num_classes):
            print(f"IoU for class {cls}: {class_iou[cls].item()}")
        return test_loss, test_pixel_acc, test_mean_iou, class_iou

    def plot_metrics(self):
        plt.figure(figsize=(12, 8))

        self.epoch += 1

        # Plot Loss
        plt.subplot(2, 2, 1)
        plt.plot(range(1, self.epoch), self.train_losses, label='Train Loss')
        plt.plot(range(1, self.epoch), self.val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()

        # Plot Pixel-wise Accuracy
        plt.subplot(2, 2, 2)
        plt.plot(range(1, self.epoch), self.pixel_accuracies, label='Pixel-wise Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Pixel-wise Accuracy')
        plt.legend()

        # Plot Mean IoU
        plt.subplot(2, 2, 3)
        plt.plot(range(1, self.epoch), self.mean_iou_scores, label='Mean IoU')
        plt.xlabel('Epoch')
        plt.ylabel('IoU')
        plt.title('Mean IoU')
        plt.legend()

        # Plot Class-wise IoU
        plt.subplot(2, 2, 4)
        class_iou_scores_np = torch.stack(self.class_iou_scores).numpy()
        for cls in range(self.num_classes):
            plt.plot(range(1, self.epoch), class_iou_scores_np[:, cls], label=f'Class {cls} IoU')
        plt.xlabel('Epoch')
        plt.ylabel('IoU')
        plt.title('Class-wise IoU')
        #plt.legend()

        plt.tight_layout()
        plt.show()


# ## Models List

# In[50]:


# Models dictionaries
models = {
    'SimpleFCN': SimpleFCN(24), # Baseline
    'FPN': smp.FPN(encoder_name="efficientnet-b3", encoder_weights="imagenet", in_channels=3, classes=24), # Good performance
    'DeepLabV3Plus': smp.DeepLabV3Plus(encoder_name="efficientnet-b3", encoder_weights="imagenet", in_channels=3, classes=24) # Best performance          
}


# ## Training Loop

# In[51]:


# Clear cache and collect garbage
torch.cuda.empty_cache()
gc.collect()

# Dictionary to store the results
model_results = {}

# Training loop for each model
for model_name, model in models.items():
    print(f"Training {model_name}...")

    # If using DataParallel use all the available GPUs
    model = nn.DataParallel(model)
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    
    epochs = 50
    lr = 0.0001
    patience = 5

    trainer = Trainer(model, train_dataloader, val_dataloader, test_dataloader, lr=lr, patience=patience)
    trainer.train(epochs)

    # Save the best model
    print(f"Saving {model_name} best model as '{model_name}_best_model.pth'...")
    torch.save(trainer.best_model_state, f"{model_name}_best_model.pth")

    # Test the model
    print(f"Testing {model_name} on test-set...")
    test_loss, test_pixel_acc, test_mean_iou, class_iou = trainer.test()

    # Store the results
    model_results[model_name] = {
        'test_loss': test_loss,
        'test_pixel_acc': test_pixel_acc,
        'test_mean_iou': test_mean_iou,
        'class_iou': class_iou,
        'epochs': epochs,
        'lr': lr,
        'patience': patience,
    }

print("All models trained, tested, and evaluated.")


# In[54]:


import csv
# Clear cache and collect garbage
torch.cuda.empty_cache()
gc.collect()

# Dictionary to store the results
model_results = {}

# Load and test the models from disk
for model_name, model in models.items():
    print(f"Loading {model_name} best model from '{model_name}_best_model.pth'...")

    # If using DataParallel use all the available GPUs
    model = nn.DataParallel(model)
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    
    # Load the saved model state
    model.load_state_dict(torch.load(f"{model_name}_best_model.pth"))
    
    # Initialize a new trainer for testing
    trainer = Trainer(model, train_dataloader, val_dataloader, test_dataloader, lr=0.0001, patience=5)
    
    # Test the model
    print(f"Testing {model_name} on test-set...")
    test_loss, test_pixel_acc, test_mean_iou, class_iou = trainer.test()

    # Store the results
    model_results[model_name] = {
        'test_loss': test_loss,
        'test_pixel_acc': test_pixel_acc,
        'test_mean_iou': test_mean_iou,
        'class_iou': class_iou,
        'epochs': 25,
        'lr': 0.0001,
        'patience': 5,
    }

print("All models loaded, tested, and evaluated.")

print()

# Print the results for each model
for model_name, results in model_results.items():
    print(f"Results for {model_name}:")
    print(f"Test Loss: {results['test_loss']}")
    print(f"Test Pixel Accuracy: {results['test_pixel_acc']}")
    print(f"Test Mean IoU: {results['test_mean_iou']}")
    # print(f"Class IoU: {results['class_iou']}")
    

# Append results to the file "results.csv"
csv_file = 'results.csv'
file_exists = os.path.isfile(csv_file)

with open(csv_file, 'a', newline='') as file:
    writer = csv.writer(file)
    if not file_exists:
        writer.writerow(['Model', 'Test Loss', 'Test Pixel Accuracy', 'Test Mean IoU', 'Epochs', 'Learning Rate'])
    for model_name, results in model_results.items():
        writer.writerow([model_name, results['test_loss'], results['test_pixel_acc'], results['test_mean_iou'], results['epochs'], results['lr']])

# Sorting models by Mean IoU
sorted_models = sorted(model_results.items(), key=lambda item: item[1]['test_mean_iou'], reverse=True)

print()
print("Models ranked by Mean IoU (descending):\n")
for model_name, results in sorted_models:
    print(f"- {model_name}: {results['test_mean_iou']}")

# Sorting models by Pixel Accuracy
sorted_models = sorted(model_results.items(), key=lambda item: item[1]['test_pixel_acc'], reverse=True)

print()
print("Models ranked by Pixel Accuracy (descending):\n")
for model_name, results in sorted_models:
    print(f"- {model_name}: {results['test_pixel_acc']}")


# # Model Evaluation
# 
# In this section, we will evaluate the trained models on the test set.

# ## Visual evaluation of produced masks

# In[55]:


def evaluate_saved_models(models, test_dataloader, device, mean, std, num_images = 2):
    for model_name, model_class in models.items():
        print(f"Evaluating {model_name}...")

        # Initialize the model architecture
        model = model_class

        # Use all the available GPUs
        model = nn.DataParallel(model)
        model.to(device)

        # Load the saved model state
        checkpoint = torch.load(f"{model_name}_best_model.pth")
        model.load_state_dict(checkpoint)

        model.eval()
        with torch.no_grad():
            for i, (images, labels) in enumerate(test_dataloader):
                images = images.to(device)
                labels = labels.to(device).long().squeeze(1)

                outputs = model(images)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                predicted_classes = torch.argmax(probabilities, dim=1)

                plt.figure(figsize=(12, 8))

                # Display original image
                plt.subplot(1, 3, 1)
                image_denormalized = denormalize_image(images[0].permute(1, 2, 0).cpu(), mean, std)
                plt.imshow(image_denormalized)
                plt.title('Original Image')
                plt.axis('off')

                # Display true label
                plt.subplot(1, 3, 2)
                plt.imshow(labels[0].cpu().numpy(), vmin=0, vmax=23)
                plt.title('True Label')
                plt.axis('off')

                # Display predicted classes
                plt.subplot(1, 3, 3)
                plt.imshow(predicted_classes[0].cpu().numpy(), vmin=0, vmax=23)
                plt.title('Predicted Classes')
                plt.axis('off')

                plt.show()

                if i == num_images - 1:
                    break

        # Clear cache and collect garbage
        torch.cuda.empty_cache()
        gc.collect()

evaluate_saved_models(models, test_dataloader, device, mean, std, num_images = 5)


# ## Gradio GUI

# In[ ]:


from torchvision import transforms
from torch import nn

# Load the saved model weights
def load_model_weights(model, model_name):
    # Load the state dict
    state_dict = torch.load(f"{model_name}_best_model.pth", map_location=torch.device('cpu'))

    # Remove the 'module.' prefix if present
    new_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            new_state_dict[key[7:]] = value  # remove 'module.' prefix
        else:
            new_state_dict[key] = value

    # Load the new state dict into the model
    model.load_state_dict(new_state_dict)

# Load saved model weights with CPU mapping if CUDA is not available
for model_name in models:
    load_model_weights(models[model_name], model_name)
    models[model_name] = models[model_name].eval().to(device)

# Define the function to segment an image
def segment_image(image, model_name):
    # Preprocess the image
    image = Image.fromarray(image).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_image = transform(image).unsqueeze(0).to(device)

    # Select the model
    model = models[model_name].to(device)

    # Perform inference
    with torch.no_grad():
        output = model(input_image)

    # Process the output
    output = torch.argmax(output.squeeze(), dim=0).cpu().numpy()

    # Normalize output for visualization
    output = (output - np.min(output)) / (np.max(output) - np.min(output))
    output = (output * 255).astype(np.uint8)

    return output

# Define the Gradio interface
image_input = gr.components.Image(type="numpy", label="Input Image")
model_input = gr.components.Dropdown(choices=list(models.keys()), label="Model")
output_image = gr.components.Image(type="numpy", label="Segmented Image")

# Create the Gradio interface
gr_interface = gr.Interface(
    fn=segment_image,
    inputs=[image_input, model_input],
    outputs=output_image,
    title="Semantic Segmentation",
    description="Upload an image and select a model to get the semantic segmentation."
)

# Launch the Gradio interface
gr_interface.launch(share=True)

