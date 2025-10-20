import pandas as pd
import os
import random
import numpy as np  # Import NumPy

# Get the current script's directory
script_dir = os.path.dirname(os.path.abspath(__file__))
# Set the path for the original CSV file
file_path = os.path.join(script_dir, '1115_LED_measured_8LED.csv')
# Set the path for the output CSV file
output_file = os.path.join(script_dir, '1115_traindata_8LED.csv')

# Read the original CSV file
df = pd.read_csv(file_path)

# Extract the LED channels and voltage columns
channels = ["F1 415nm", "F2 445nm", "F3 480nm", "F4 515nm", "F5 555nm", "F6 590nm", "F7 630nm", "F8 680nm", "Clear",
            "Near IR"]  # Spectral data columns
voltages = ["Voltage1", "Voltage2", "Voltage3", "Voltage4", "Voltage5", "Voltage6", "Voltage7", "Voltage8"]  # LED voltage columns

# Define the baseline voltage value
baseline_voltage = 0.0

# Identify the rows where each LED is being adjusted
led_ranges = {}
for i, voltage in enumerate(voltages):
    # Find the rows where the voltage of each LED is not the baseline voltage, and all other LEDs are at baseline voltage
    condition = (df[voltage] != baseline_voltage)
    for other_voltage in voltages:
        if other_voltage != voltage:
            condition &= (df[other_voltage] == baseline_voltage)
    led_ranges[voltage] = df[condition]  # Store the adjustment data for each LED in a dictionary

# Store new data
new_data = []
target_data_count = 100000  # Target number of data points

# Generate data randomly until the target count is reached
data_count = 0
while data_count < target_data_count:
    total_spectrum = []  # Store total spectral data
    voltage_info = []  # Store LED voltage data

    # Loop through each LED
    for led_index in range(len(voltages)):
        # Randomly select a voltage
        voltage_options = led_ranges[voltages[led_index]]
        if not voltage_options.empty:  # Ensure there is available voltage data
            random_voltage = voltage_options.sample(1)  # Randomly choose one row
            spectral_intensity = random_voltage[channels].values.flatten()  # Extract spectral intensity
            voltage_value = random_voltage[voltages[led_index]].values.flatten()  # Extract voltage value

            total_spectrum.append(spectral_intensity)  # Add spectral intensity to total spectrum data
            voltage_info.append(voltage_value[0])  # Record the voltage value

    # Sum the spectral intensities
    total_spectrum_sum = np.sum(total_spectrum, axis=0)  # Calculate the sum using np.sum

    # Check if the sum exceeds 65535
    if np.all(total_spectrum_sum <= 65535):  # Check if all elements are less than or equal to 65535
        # Record the sum and voltage information
        new_data.append((*total_spectrum_sum, *voltage_info))  # Include the spectral intensity sum and voltage info
        data_count += 1  # Increase the count of generated data
        print(f"Generated data point {data_count}")  # Output the number of generated data points
    else:
        print(f"Spectral intensity sum {total_spectrum_sum} exceeds 65535, regenerating data")  # If the sum exceeds 65535, regenerate data

# Create DataFrame and set column names
columns = channels + voltages  # Combine spectral data columns and voltage columns as DataFrame column names
result_df = pd.DataFrame(new_data, columns=columns)  # Create a new DataFrame

# Save the result as a new CSV file
result_df.to_csv(output_file, index=False)

print(f"New data has been saved to {output_file}")  # Output the saved file path
