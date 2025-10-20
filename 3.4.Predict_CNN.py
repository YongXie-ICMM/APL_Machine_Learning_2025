import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import time

# ==== CNN model (same as before) ====
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv1d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(256)
        self.fc1 = nn.Linear(256 * 1, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 8)

    def forward(self, x):
        x = nn.functional.relu(self.bn1(self.conv1(x)))
        x = nn.functional.max_pool1d(x, 2)
        x = nn.functional.relu(self.bn2(self.conv2(x)))
        x = nn.functional.max_pool1d(x, 2)
        x = nn.functional.relu(self.bn3(self.conv3(x)))
        x = nn.functional.max_pool1d(x, 2)
        x = x.view(x.size(0), -1)
        x = nn.functional.relu(self.fc1(x))
        x = nn.functional.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ==== Load model ====
model = CNN()
model.load_state_dict(torch.load('1118_8LED.pth'))
model.eval()

# ==== LED voltage ranges ====
led_voltage_ranges = [
    (2.4, 3.0),  # LED1
    (1.6, 1.98),  # LED2
    (1.64, 2.06),  # LED3
    (2.1, 2.80),  # LED4
    (2.35, 2.77),  # LED5
    (2.4, 3.05),  # LED6
    (1.7, 2.0),  # LED7
    (2.8, 3.2)  # LED8
]

def denormalize_voltage(y_normalized, voltage_ranges):
    y_denormalized = np.zeros_like(y_normalized)
    for i, (min_val, max_val) in enumerate(voltage_ranges):
        y_denormalized[i] = y_normalized[i] * (max_val - min_val) + min_val
    return y_denormalized

def log_normalize(data, max_value=65535):
    data = np.clip(data, 1, max_value)
    return np.log(data) / np.log(max_value)

# ==== Start timer ====
start_time = time.time()

# ==== Input spectrum (target) ====
target_spectrum_input = "8579	677	1117  4916	3498	18483	7421	1578"
target_spectrum = np.array([float(x) for x in target_spectrum_input.split()], dtype=float)

new_data_normalized = log_normalize(target_spectrum.astype(np.float32))
new_data_tensor = torch.tensor(new_data_normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

# ==== Predict LED voltages ====
with torch.no_grad():
    prediction_normalized = model(new_data_tensor)
    prediction_normalized = torch.clamp(prediction_normalized, 0, 1)

predicted_voltages_normalized = prediction_normalized.numpy().flatten()
predicted_voltages = denormalize_voltage(predicted_voltages_normalized, led_voltage_ranges)
predicted_voltages_rounded = [round(v, 2) for v in predicted_voltages]

print("Predicted LED voltages:", predicted_voltages_rounded)

# ==== Load measured data ====
data = pd.read_csv("LED_measured.csv")
spectrum_columns = ["F1 415nm", "F2 445nm", "F3 480nm", "F4 515nm",
                    "F5 555nm", "F6 590nm", "F7 630nm", "F8 680nm"]
voltage_columns = [f"Voltage{i}" for i in range(1, 9)]

# ==== Find spectrum for each LED ====
predicted_spectrum_total = np.zeros(8)
for i, v in enumerate(predicted_voltages_rounded):
    voltage_col = voltage_columns[i]
    idx = (data[voltage_col] - v).abs().idxmin()
    spectrum_row = data.loc[idx, spectrum_columns].values.astype(float)
    predicted_spectrum_total += spectrum_row

predicted_spectrum_total = [round(val, 2) for val in predicted_spectrum_total]
print("Predicted Spectrum (summed):", predicted_spectrum_total)

# ==== Calculate error ====
current_spectrum = np.array(predicted_spectrum_total, dtype=float)
error = np.linalg.norm(target_spectrum - current_spectrum)
print("Prediction Error (L2 norm):", round(error, 4))

# ==== End timer ====
end_time = time.time()
elapsed_time = end_time - start_time
print("Total prediction time: {:.4f} seconds".format(elapsed_time))
