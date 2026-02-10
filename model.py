# Admission prediction system

### **Workflow**
# - import libraries
# - load dataset
# - data cleaning
# - define X and y
# - train test split
# - features scaling
# - convert to pytorch tensors
# - create dataset and dataloader
# - create model
# - define loss and optimizer
# - training loop
# - make prediction on test data
# - model evaluation
# - save the model

# Import libraries
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

import torch 
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import pickle 
# Load Dataset
df = pd.read_csv("data/Admission_Predict.csv")

df.head()
# Data cleaning
# 1. drop unwanted column
df.drop(columns=["Serial No."], inplace= True)

# checking for missing values
df.isnull().sum().sort_values(ascending=True)
df.columns

# Define X and y
X = df.drop(columns=["Chance of Admit "]).values
y = df["Chance of Admit "].values

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state= 42)

# Features scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#convert to pytorch tensor
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

X_test = torch.tensor(X_test, dtype= torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)


# create dataset 
class AdmissionDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, index):
        return self.X[index], self.y[index]
    
    
train_dataset = AdmissionDataset(X_train, y_train)
test_dataset = AdmissionDataset(X_test, y_test)

# create data loader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle= True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle= False)


class ANN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )
    
    def forward(self, x):
        return self.net(x)
# create model
model = ANN(X_train.shape[1])
# define loss and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr = 0.01)
# training loop
epochs = 100

def train_model():
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()   # reset gradient
            outputs = model(X_batch) # forward pass
            loss = criterion(outputs, y_batch)
            loss.backward()  # back propagation
            optimizer.step()

            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epochs: [{epoch + 1}/{epochs}], Loss: {epoch_loss:.4f}")

    # evaluate model
    model.eval()
    mae = 0

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            preds = model(X_batch)
            mae += torch.mean(torch.abs(preds - y_batch)).item()

    mae /= len(test_loader)

    print(f"Test MAE: {mae}")
    # make prediction
    model.eval()

    sample = X_test[0].unsqueeze(0)  #add batch dimention

    with torch.no_grad():
        prediction = model(sample)


    print(f"Prediction Chance: {prediction.item()}")
    print(f"Actual Chance: {y_test[0].item()}")

    torch.save(model.state_dict(), "ann_model.pth")

    import joblib
    joblib.dump(scaler, "scaler.pkl")

if __name__ == '__main__':
    train_model()