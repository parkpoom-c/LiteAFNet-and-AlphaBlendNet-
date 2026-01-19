import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from data import trainloader, NAMES
from model import CustomResNet50
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'Using device: {device}')

#fusion_type options:
#    - "none"    : no additional fusion 
#    - "light"   : LiteAFNet 
#    - "dynamic" : AlphaBlendNet 

fusion_type = "none" 
num_class = len(NAMES)
num_epoch = 100 # number of training epochs


print(f"\nTraining with Fusion: {fusion_type.upper()}")

model = CustomResNet50(num_classes=num_class, fusion_type=fusion_type).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()
scaler = GradScaler()


for epoch in range(num_epoch):
    print(f'\nEpoch {epoch + 1}/{num_epoch} for {fusion_type.upper()}...')
    model.train()
    running_loss = 0.0
# Iterate over all mini-batches from the DataLoader
    for batch_idx, batch in enumerate(trainloader):
        (image, sobel, histo), label = batch

        image = image.to(device)
        sobel = sobel.to(device)
        histo = histo.to(device)
        label = label.to(device)

        optimizer.zero_grad()
        with autocast():
            output = model(image, sobel, histo)
            loss = criterion(output, label)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        print(f'Batch {batch_idx + 1}/{len(trainloader)} - Loss: {loss.item():.4f}')

    avg_loss = running_loss / len(trainloader)
    print(f'Epoch {epoch + 1} Average Loss: {avg_loss:.4f}')

# Save trained model weights
model_path = f'model_{fusion_type}.pth'
torch.save(model.state_dict(), model_path)
print(f'Model saved to {model_path}')
