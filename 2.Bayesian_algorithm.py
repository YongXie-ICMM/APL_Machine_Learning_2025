import serial
import pandas as pd
import os
import time
import numpy as np
import optuna
from datetime import datetime
import matplotlib.pyplot as plt
import set_zero

# Get the directory where the current script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, '1021bayes——n=400.csv')
target_spectrum = np.array([216,2530,1557,2144,2692,2450,1810,717])

# Initialize serial communication
ser = serial.Serial(
    port='COM13',  # Modify this to your serial port number
    baudrate=115200,
    timeout=1
)

# Check if the serial port is open
if ser.is_open:
    print(f"Connected to {ser.portstr}")
else:
    print("Failed to connect to the serial port.")
    exit()

# Define headers for the CSV file
headers = ["F1 415nm", "F2 445nm", "F3 480nm", "F4 515nm", "F5 555nm", "F6 590nm", "F7 630nm", "F8 680nm", "Clear",
           "Near IR", "Voltage1", "Voltage2", "Voltage3", "Voltage4", "Voltage5", "Voltage6", "Voltage7", "Voltage8",
           "Error", "Time"]

# Create the CSV file if it does not exist
if not os.path.exists(file_path):
    pd.DataFrame(columns=headers).to_csv(file_path, index=False)

# Wavelengths corresponding to each spectral channel
wavelengths = ["415nm", "445nm", "480nm", "515nm", "555nm", "590nm", "630nm", "680nm"]

# Define auxiliary functions

# Function to read sensor data from the serial port
def read_sensor_data(ser):
    line = ser.readline().decode('utf-8').strip()
    if line:
        data = line.split(',')
        if len(data) == 18:  # Check if the data has 18 elements
            return list(map(float, data))  # Convert data to float and return
    return None

# Function to adjust the LED voltages
def adjust_leds(ser, led_voltages):
    ser.reset_input_buffer()
    ser.write("set\n".encode('utf-8'))  # Send 'set' command to Arduino
    time.sleep(0.1)  # Wait for Arduino to process the command
    led_voltages = [round(voltage, 2) for voltage in led_voltages]  # Round voltages to 2 decimal places
    ser.write(f"{','.join(map(str, led_voltages))}\n".encode('utf-8'))  # Send LED voltages to Arduino
    time.sleep(0.1)  # Wait for Arduino to process the voltage change

# Function to read spectrum data from the sensor
def read_spectrum(ser):
    ser.reset_input_buffer()
    ser.write("read\n".encode('utf-8'))  # Send 'read' command to Arduino
    time.sleep(1)  # Wait for the sensor to take a reading
    return read_sensor_data(ser)  # Read sensor data

# Define the objective function for Optuna
def objective(trial):
    # Define the voltage ranges for each LED
    led_voltage_ranges = [
        (2.4, 3.0),  # LED1 voltage range
        (1.6, 1.98),  # LED2 voltage range
        (1.64, 2.06),  # LED3 voltage range
        (0, 0),  # LED4 voltage range (no voltage applied)
        (0, 0),  # LED5 voltage range (no voltage applied)
        (0, 0),  # LED6 voltage range (no voltage applied)
        (0, 0),  # LED7 voltage range (no voltage applied)
        (0, 0)  # LED8 voltage range (no voltage applied)
    ]

    # Suggest voltages for each LED
    led_voltages = []
    for i in range(8):
        led_voltages.append(trial.suggest_float(f'ledvoltage{i + 1}', *led_voltage_ranges[i]))  # Using defined voltage ranges

    print(f"Optimizing LED voltages: {led_voltages}")

    # Adjust LEDs with the suggested voltages
    adjust_leds(ser, led_voltages)
    time.sleep(1.5)  # Wait for the LEDs to stabilize

    # Read spectrum data from the sensor
    sensor_data = read_spectrum(ser)
    print(f"Received sensor data: {sensor_data}")

    if sensor_data:
        # Extract the spectrum data (first 8 values)
        current_spectrum = np.array(sensor_data[:8])

        # Compute the L2 norm (Euclidean distance) between the target and current spectra
        error = np.linalg.norm(target_spectrum - current_spectrum)
        print(f"L2 Norm Error: {error}")

        # Prepare data for saving to CSV
        sensor_data_trimmed = sensor_data[:10]  # Extract relevant sensor data
        sensor_data_trimmed.extend(led_voltages)  # Add LED voltages
        sensor_data_trimmed.append(error)  # Add error
        sensor_data_trimmed.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))  # Add current timestamp

        # Save the data to CSV
        df = pd.DataFrame([sensor_data_trimmed], columns=headers[:10] + [f"Voltage{i}" for i in range(1, 9)] + ["Error", "Time"])
        df.to_csv(file_path, mode='a', header=False, index=False)

        # Return the error value for Optuna to minimize
        return round(error, 3)
    else:
        print("Failed to receive sensor data.")
        return float('inf')  # Return a very high value if no data is received

# Function to plot the spectrum (optional visualization)
def plot_spectrum(target, current, trial_number, error):
    global fig, ax  # Use global variables to access the figure and axes

    if 'fig' not in globals():  # If the plot does not exist, create a new one
        fig, ax = plt.subplots()
        ax.set_xlabel('Wavelength')
        ax.set_ylabel('Intensity')
        ax.set_title(f'Trial {trial_number}: Error = {error:.3f}')
        ax.legend()
        ax.grid(True)
        plt.ion()  # Enable interactive mode to update the plot in real-time

    ax.clear()  # Clear previous plot contents

    # Plot the target and current spectra
    ax.plot(wavelengths, target, 'r-', label='Target Spectrum')
    ax.plot(wavelengths, current, 'bo-', label='Current Spectrum')
    ax.legend()

    # Update plot title and legend
    ax.set_title(f'Trial {trial_number}: Error = {error:.3f}')
    ax.legend(loc='upper right')

    # Redraw the plot
    plt.draw()
    plt.pause(0.1)  # Control the refresh rate of the plot

# Record the start time of the optimization process
start_time = datetime.now()

# Create an Optuna study for Bayesian optimization (minimize error)
study = optuna.create_study(direction='minimize')

# Callback function to print trial results
def print_trial(study, trial):
    trial.params = {k: round(v, 3) for k, v in trial.params.items()}  # Round parameters to 3 decimal places
    trial.value = round(trial.value, 3)  # Round the error to 3 decimal places
    print(f"Trial {trial.number} finished with value: {trial.value} and parameters: {trial.params}. Best is trial {study.best_trial.number} with value: {study.best_trial.value}.")

# Optimize the objective function using 400 trials
study.optimize(objective, n_trials=400, callbacks=[lambda study, trial: print_trial(study, trial)])

# Output the best result found by Optuna
best_trial = study.best_trial
best_trial.params = {k: round(v, 3) for k, v in best_trial.params.items()}  # Round the best parameters
best_trial.value = round(best_trial.value, 3)  # Round the best error
print(f"Best LED voltages: {best_trial.params} with error: {best_trial.value}")

# Wait before resetting the LED voltages
time.sleep(5)
set_zero.set_led_voltage_to_zero('COM13')

# Calculate and print the total duration of the optimization process
total_duration = (datetime.now() - start_time).total_seconds()
print(f"Total duration: {total_duration} seconds.")
