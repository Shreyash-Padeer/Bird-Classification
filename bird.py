# IMPORTS 
import sys
from torchvision import datasets
from torchvision.transforms import ToTensor
from torchvision import transforms
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
import torch.optim as optim
import torch
import torchvision.transforms as transforms
import pandas as pd
import csv
from tqdm import tqdm

# Set seed for reproducibility
seed = 0
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# convolutional block
def conv_block(in_channels, out_channels, pool=False):
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)

class birdClassifier(nn.Module):
    def __init__(self, in_channels, num_classes, DROPOUT_RATE = 0.22158189250558316):
        super(birdClassifier, self).__init__()

        self.DROPOUT_RATE = DROPOUT_RATE

        self.conv1 = conv_block(in_channels, 64)
        self.conv2 = conv_block(64, 128, pool=True)
        self.conv3 = conv_block(128, 128)
        self.conv4 = conv_block(128, 256, pool=True)
        self.conv5 = conv_block(256, 256)
        self.conv6 = conv_block(256, 256)
        self.conv7 = conv_block(256, 512, pool=True)
        self.conv8 = conv_block(512, 512)
        self.conv9 = conv_block(512, 512)
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # Adaptive pooling
            nn.Flatten(),
            nn.Dropout(self.DROPOUT_RATE),
            nn.Linear(512, num_classes)
        )

    def forward(self, xb):
        out = self.conv1(xb)
        out = self.conv2(out)
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.conv5(out)
        out = self.conv6(out)
        out = self.conv7(out)
        out = self.conv8(out)
        out = self.conv9(out)
        out = self.classifier(out)
        return out


def load_data(dataPath,BATCH_SIZE , is_train=True):
    
    batch_size = BATCH_SIZE

    # Preprocessing
    preprocess = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5],
                             std=[0.225, 0.225, 0.225])
    ])

    # Load dataset
    dataset = datasets.ImageFolder(root=dataPath, transform=preprocess)

    if is_train:
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader
    else:
        test_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        return test_loader

def train(dataPath, modelPath):

    BATCH_SIZE = 38
    NUM_CLASSES = 10
    EPOCHS = 2
    DROPOUT_RATE = 0.22158189250558316  

    train_loader, val_loader = load_data(dataPath, BATCH_SIZE, is_train=True)

    model = birdClassifier(in_channels=3, num_classes=NUM_CLASSES, DROPOUT_RATE=DROPOUT_RATE)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0004006614536263934)  # Using Adam optimizer
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    best_acc = 0

    # Training and Validation Loop
    for epoch in tqdm(range(EPOCHS)):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for i, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total_train += targets.size(0)
            correct_train += predicted.eq(targets).sum().item()

        # Validation loop
        model.eval()
        correct_val = 0
        total_val = 0
        val_loss = 0.0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)                
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total_val += targets.size(0)
                correct_val += predicted.eq(targets).sum().item()
                        
        val_accuracy = 100. * correct_val / total_val  
        if val_accuracy > best_acc:
            best_acc = val_accuracy
            torch.save(model.state_dict(),modelPath)
        
        scheduler.step(val_loss)  


def predict(weights_path, test_loader, device):

    model = birdClassifier(in_channels=3, num_classes=10).to(device)
    model.load_state_dict(torch.load(weights_path))  
    model.eval()  
    predictions = []
    with torch.no_grad():  
        for images, labels in test_loader:
            images = images.to(device)  
            output = model(images)
            preds = output.argmax(dim=1)
            predictions.extend(preds.cpu().numpy())
    
    output_csv = 'bird.csv'
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Predicted_Label'])
        for label in predictions:
            writer.writerow([label])

    return predictions

def test(modelPath, dataPath):

    BATCH_SIZE = 32
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_loader = load_data(dataPath, BATCH_SIZE, is_train=False)
    predict(modelPath, test_loader, device)


if __name__ == "__main__": 
    dataPath = sys.argv[1]
    trainStatus = sys.argv[2]
    modelPath = sys.argv[3]

    if trainStatus == "train":
        train(dataPath, modelPath)
    else:
        test(modelPath,dataPath)