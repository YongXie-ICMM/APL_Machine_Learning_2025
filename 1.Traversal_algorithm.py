import serial
import pandas as pd
import os
import time
import numpy as np
from datetime import datetime
import itertools
import matplotlib.pyplot as plt
import set_zero

# Get the directory where the current script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
# Set the file path
file_path = os.path.join(script_dir, '1031traversal——2.7, 1.85, 0, 0, 0, 0, 0, 0.csv')
# Target spectrum data
target_spectrum = np.array([216, 2530, 1557, 2144, 2692, 2450, 1810, 717])

# Initialize serial communication
ser = serial.Serial(
    port='COM13',  # Modify to your serial port
    baudrate=115200,
    timeout=1
)

# Check if serial connection is successful
if ser.is_open:
    print(f"Connected to {ser.portstr}")
else:
    print("Failed to connect to the serial port.")
    exit()

# Define headers for CSV file
headers = ["F1 415nm", "F2 445nm", "F3 480nm", "F4 515nm", "F5 555nm", "F6 590nm", "F7 630nm", "F8 680nm", "Clear",
           "Near IR", "Voltage1", "Voltage2", "Voltage3", "Voltage4", "Voltage5", "Voltage6", "Voltage7", "Voltage8",
           "Error", "Time"]

# Create a new CSV file if it doesn't exist
if not os.path.exists(file_path):
    pd.DataFrame(columns=headers).to_csv(file_path, index=False)

# Wavelengths for spectrum
wavelengths = ["415nm", "445nm", "480nm", "515nm", "555nm", "590nm", "630nm", "680nm"]

# Define auxiliary functions
def read_sensor_data(ser):
    line = ser.readline().decode('utf-8').strip()  # Read and strip the serial data
    if line:
        data = line.split(',')  # Split the data by commas
        if len(data) == 18:  # Ensure the data length is 18
            return list(map(float, data))  # Convert to float and return
    return None

# Define function to adjust LED voltages
def adjust_leds(ser, led_voltages):
    ser.reset_input_buffer()  # Clear the input buffer
    ser.write("set\n".encode('utf-8'))  # Send the 'set' command to the device
    time.sleep(0.1)  # Wait for the device to process the command
    led_voltages = [round(voltage, 2) for voltage in led_voltages]  # Round voltages to two decimal places
    ser.write(f"{','.join(map(str, led_voltages))}\n".encode('utf-8'))  # Send the voltage values to the device
    time.sleep(0.1)  # Wait for the device to process the voltages

# Define function to read the spectrum data
def read_spectrum(ser):
    ser.reset_input_buffer()  # Clear the input buffer
    ser.write("read\n".encode('utf-8'))  # Send the 'read' command to the device
    return read_sensor_data(ser)  # Read and return the sensor data

# Define the brute force search function to find the best LED voltage combination
def brute_force_search():
    # Define the possible voltage ranges for each LED
    led_voltage_ranges = [
        np.arange(2.4, 3.0, 0.05),  # LED1 voltage range
        np.arange(1.6, 1.98, 0.05),  # LED2 voltage range
        np.arange(1.64, 2.06, 0.05),  # LED3 voltage range
        [0],  # LED4 voltage range (set to a fixed value of 0)
        [0],  # LED5 voltage range (set to a fixed value of 0)
        [0],  # LED6 voltage range (set to a fixed value of 0)
        [0],  # LED7 voltage range (set to a fixed value of 0)
        [0],  # LED8 voltage range (set to a fixed value of 0)
    ]

    best_error = float('inf')  # Initialize the best error as infinity
    best_voltages = None  # Initialize the best voltage combination as None

    # Generate all possible voltage combinations
    for voltages in itertools.product(*led_voltage_ranges):
        adjust_leds(ser, voltages)  # Adjust the LEDs to the current voltage combination
        time.sleep(3)  # Wait for the sensor to stabilize

        # Read the current spectrum data
        sensor_data = read_spectrum(ser)
        print(f"Received sensor data: {sensor_data}")

        if sensor_data:
            current_spectrum = np.array(sensor_data[:8])  # Extract the first 8 values as the current spectrum

            # Calculate the L2 norm (Euclidean distance) between the target and current spectrum
            error = np.linalg.norm(target_spectrum - current_spectrum)
            print(f"L2 Norm Error: {error}")

            # If the current combination has a smaller error, update the best result
            if error < best_error:
                best_error = error
                best_voltages = voltages

            # Extract LED voltages and spectrum data
            sensor_data_trimmed = sensor_data[:10]  # Extract the first 10 sensor data points
            sensor_data_trimmed.extend(voltages)  # Add the current LED voltages
            sensor_data_trimmed.append(error)  # Add the error value
            sensor_data_trimmed.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))  # Add the current time

            # Create a DataFrame and write it to the CSV file
            df = pd.DataFrame([sensor_data_trimmed], columns=headers[:10] + [f"Voltage{i}" for i in range(1, 9)] + ["Error", "Time"])
            df.to_csv(file_path, mode='a', header=False, index=False)  # Append the data to the CSV file

            # Plot the spectrum
            plot_spectrum(target_spectrum, current_spectrum, voltages, error)
        else:
            print("Failed to receive sensor data.")  # If no sensor data is received

    return best_voltages, best_error  # Return the best voltage combination and error

# Define the function to plot the spectrum
def plot_spectrum(target, current, voltages, error):
    global fig, ax  # Use global variables to ensure access to the figure and axis objects created earlier

    if 'fig' not in globals():  # If the figure object doesn't exist, create a new figure and axis
        fig, ax = plt.subplots()
        ax.set_xlabel('Wavelength')
        ax.set_ylabel('Intensity')
        ax.set_title(f'Voltages: {voltages}, Error = {error:.3f}')
        ax.legend()
        ax.grid(True)
        plt.ion()  # Enable interactive mode to update the plot in real-time

    ax.clear()  # Clear the previous plot

    # Plot the target and current spectra
    ax.plot(wavelengths, target, 'r-', label='Target Spectrum')
    ax.plot(wavelengths, current, 'bo-', label='Current Spectrum')
    ax.legend()

    # Update the title and legend
    ax.set_title(f'Voltages: {voltages}, Error = {error:.3f}')
    ax.legend(loc='upper right')

    # Draw and refresh the plot
    plt.draw()
    plt.pause(0.1)  # Control the interval for refreshing the plot

# Record the total time
start_time = datetime.now()

# Use brute force to search for the best LED voltage combination
best_voltages, best_error = brute_force_search()

# Wait for 5 seconds
time.sleep(5)
# Set LED voltages to zero
set_zero.set_led_voltage_to_zero('COM13')

# Output the best result
print(f"Best LED voltages: {best_voltages} with error: {best_error}")

# Calculate and print the total duration
total_duration = (datetime.now() - start_time).total_seconds()
print(f"Total duration: {total_duration} seconds.")
