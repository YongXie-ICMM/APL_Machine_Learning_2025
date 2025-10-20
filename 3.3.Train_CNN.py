import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np

# Load the data
file_path = '1115_traindata_8LED.csv'  # Path to the data file
data = pd.read_csv(file_path)  # Read data from the CSV file

# Assume the first eight columns are input features (spectrum data) and columns 11 to 13 are the target LED voltages
X = data.iloc[:, :8].values  # Spectrum data (8 columns)
y = data.iloc[:, 10:18].values  # LED voltage data (8 columns, LED1 to LED8)

# LED voltage ranges
led_voltage_ranges = [
    (2.4, 3.0),  # LED1 voltage range
    (1.6, 1.98), # LED2 voltage range
    (1.64, 2.06),  # LED3 voltage range
    (2.1, 2.80),# LED4 voltage range
    (2.35, 2.77),# LED5 voltage range
    (2.4, 3.05),  # LED6 voltage range
    (1.7, 2.0),  # LED7 voltage range
    (2.8, 3.2) # LED8 voltage range
]

# Function to normalize data
def normalize(data, data_ranges):
    """Normalize the LED voltage data"""
    normalized_data = np.zeros_like(data)  # Initialize the normalized data
    for i, (min_val, max_val) in enumerate(data_ranges):
        normalized_data[:, i] = (data[:, i] - min_val) / (max_val - min_val)  # Normalization formula
    return normalized_data

# Log normalization for spectrum data
def log_normalize(data, max_value=65535):
    """Logarithmic normalization for spectrum data"""
    data = np.clip(data, 1, max_value)  # Avoid negative infinity in log calculation
    return np.log(data) / np.log(max_value)  # Log normalization formula

# Normalize the spectrum and LED voltage data
X_normalized = log_normalize(X)  # Logarithmic normalization for spectrum data
y_normalized = normalize(y, led_voltage_ranges)  # Normalize LED voltage data

# Save the normalized data
normalized_data = pd.DataFrame(np.hstack((X_normalized, y_normalized)),
                               columns=[f'Spectrum_{i+1}' for i in range(X_normalized.shape[1])] +
                                       [f'LED_Voltage_{i+1}' for i in range(y_normalized.shape[1])])
normalized_data.to_csv('1118normalized_data.csv', index=False)  # Save the data to a CSV file

# Split data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X_normalized, y_normalized, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Convert data to PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)  # Add an extra dimension for CNN input
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

# Load the data into DataLoader
train_data = TensorDataset(X_train_tensor, y_train_tensor)  # Training set
train_loader = DataLoader(train_data, batch_size=16, shuffle=True)  # Load training data in batches
val_data = TensorDataset(X_val_tensor, y_val_tensor)  # Validation set
val_loader = DataLoader(val_data, batch_size=8, shuffle=False)  # Don't shuffle validation data

# Define the CNN model class
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv1d(1, 64, kernel_size=3, padding=1)  # First convolution layer, 1 input channel, 64 output channels
        self.bn1 = nn.BatchNorm1d(64)  # Batch normalization layer
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)  # Second convolution layer, 64 to 128 channels
        self.bn2 = nn.BatchNorm1d(128)  # Batch normalization layer
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)  # Third convolution layer, 128 to 256 channels
        self.bn3 = nn.BatchNorm1d(256)  # Batch normalization layer
        self.fc1 = nn.Linear(256 * 1, 512)  # Fully connected layer 1
        self.fc2 = nn.Linear(512, 256)  # Fully connected layer 2
        self.fc3 = nn.Linear(256, 8)  # Output layer with 8 outputs (LED voltages)

    def forward(self, x):
        """Forward pass"""
        x = nn.functional.relu(self.bn1(self.conv1(x)))  # Convolution + ReLU activation
        x = nn.functional.max_pool1d(x, 2)  # Max pooling
        x = nn.functional.relu(self.bn2(self.conv2(x)))  # Convolution + ReLU activation
        x = nn.functional.max_pool1d(x, 2)  # Max pooling
        x = nn.functional.relu(self.bn3(self.conv3(x)))  # Convolution + ReLU activation
        x = nn.functional.max_pool1d(x, 2)  # Max pooling
        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = nn.functional.relu(self.fc1(x))  # Fully connected layer 1
        x = nn.functional.relu(self.fc2(x))  # Fully connected layer 2
        x = self.fc3(x)  # Output layer
        return x

# Initialize the model and optimizer
model = CNN()

# Use Adam optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()  # Mean Squared Error loss function

# Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=True)

# Train the model and record the loss
num_epochs = 100  # Number of epochs
train_losses = []  # List to record training loss
val_losses = []  # List to record validation loss
best_val_loss = float('inf')  # Initialize the best validation loss

for epoch in range(num_epochs):
    model.train()
    epoch_train_loss = 0
    for inputs, targets in train_loader:
        optimizer.zero_grad()  # Clear gradients
        outputs = model(inputs)  # Forward pass
        loss = criterion(outputs, targets)  # Compute the loss
        loss.backward()  # Backward pass
        optimizer.step()  # Update parameters
        epoch_train_loss += loss.item()

    epoch_train_loss /= len(train_loader)  # Average training loss
    train_losses.append(epoch_train_loss)

    model.eval()
    epoch_val_loss = 0
    with torch.no_grad():  # No gradient calculation during evaluation
        for inputs, targets in val_loader:
            outputs = model(inputs)  # Forward pass
            loss = criterion(outputs, targets)  # Compute the loss
            epoch_val_loss += loss.item()

    epoch_val_loss /= len(val_loader)  # Average validation loss
    val_losses.append(epoch_val_loss)
    scheduler.step(epoch_val_loss)  # Adjust learning rate

    if epoch_val_loss < best_val_loss:
        best_val_loss = epoch_val_loss
        torch.save(model.state_dict(), '1118_8LED.pth')  # Save the best model

    if (epoch + 1) % 2 == 0:  # Print loss every 2 epochs
        print(f'Epoch [{epoch + 1}/{num_epochs}], Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}')

print("Model training complete and best model saved as best_model.pth")

# Plot the loss curves
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Loss Curve')
plt.show()

# Denormalization function
def denormalize(data, data_ranges):
    """Denormalize LED voltage data"""
    denormalized_data = np.zeros_like(data)
    for i, (min_val, max_val) in enumerate(data_ranges):
        denormalized_data[:, i] = data[:, i] * (max_val - min_val) + min_val  # Denormalization formula
    return denormalized_data

# Log denormalization function
def log_denormalize(data, max_value=65535):
    """Logarithmic denormalization for spectrum data"""
    return np.exp(data * np.log(max_value))  # Log denormalization formula

# Evaluate the model
model.load_state_dict(torch.load('1118_8LED.pth'))  # Load the best model
model.eval()
with torch.no_grad():  # No gradient calculation during evaluation
    y_pred_tensor = model(X_test_tensor)  # Get predictions
    y_pred_normalized = y_pred_tensor.numpy()  # Convert to numpy array
    # Denormalize LED voltage and spectrum data
    y_pred = denormalize(y_pred_normalized, led_voltage_ranges)  # Denormalize LED voltage
    X_pred = log_denormalize(X_test_tensor.numpy().squeeze(1))  # Log denormalize spectrum data
    test_loss = criterion(y_pred_tensor, y_test_tensor).item()  # Compute test loss
    print(f'Test Loss: {test_loss:.4f}')
