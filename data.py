import os
import glob
from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

# Mapping class id -> class name
NAMES = {
    0: "Flatback",
    1: "Green",
    2: "Hawksbill",
    3: "Kemp-s-Ridley",
    4: "Leatherback",
    5: "Loggerhead",
    6: "Olive-Ridley",
}



def compute_sobel(gray):
    # Sobel x and y then combine magnitude -> sqrt(gt**2 + gy**2)
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.sqrt(grad_x**2 + grad_y**2)
    sobel = np.expand_dims(sobel, axis=-1)
    # normalize in  range [0,255] 
    sobel = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX)
    sobel = sobel.astype(np.uint8)
    #return uint8 / shape (H,W,1)
    return sobel


def compute_histogram(gray, bins=256):
    hist = cv2.calcHist([gray], [0],None, [bins],[0,256]).astype(np.float32).flatten()
    s = float(hist.sum())

    #distribution : sum=1 (normalize )
    if s > 0:
        hist /= s
    return hist


def feature_egn(img):
    img = Image.open(img).convert("RGB")
    img_array = np.array(img)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    #Sobel magnitude (H,W,1) uint8
    sobel = compute_sobel(gray)
    #Gray histogram (256,) float32
    hist = compute_histogram(gray)

    return img_array,sobel,hist


class CustomData(Dataset):
    def __init__(self, img_path, transform=None,sobel_transform=None):
        self.img_path = img_path
        self.transform = transform
        self.sobel_transform  = sobel_transform  

    def __len__(self):
        return len(self.img_path)

    def __getitem__(self, idx):
        img_path = self.img_path[idx]

        img,sobel,hist = feature_egn(img_path)
        img = Image.fromarray(img)  
        sobel = Image.fromarray(sobel)

        img_dir, img_file = os.path.split(img_path)
        label_dir = img_dir.replace('images', 'labels')
        label_file = img_file.replace('.jpg', '.txt').replace('.png', '.txt')
        label_path = os.path.join(label_dir, label_file)
        with open(label_path, 'r') as f:
            num_cls = f.read(1)
            label = int(num_cls)

        if self.transform:
            img = self.transform(img)
        if self.sobel_transform:
            sobel = self.sobel_transform(sobel)

        hist = torch.tensor(hist, dtype=torch.float32)
        labels = torch.tensor(label, dtype=torch.int64)

        return (img,sobel,hist) , labels
    


sobel_transform = T.Compose([
    T.Resize((640, 640)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.ToTensor(),
    
    T.Normalize(mean=[0.5], std=[0.5])  
])
tranform = T.Compose(
    [
        T.Resize((640,640)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  

    ]
)



data_path = glob.glob("data/sea-turtle/*.jpg", recursive=False)

train_dataset = CustomData(data_path, transform=tranform, sobel_transform=sobel_transform)
trainloader = DataLoader(train_dataset,shuffle=True, batch_size=4)
