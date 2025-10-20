import serial
import pandas as pd
import os
import time
from datetime import datetime
import set_zero

# Get the current directory of the script
script_dir = os.path.dirname(os.path.abspath(__file__))
# Define the file path to save the data in CSV format
file_path = os.path.join(script_dir, '1115_LED_measured.csv')

# Initialize serial communication
ser = serial.Serial(
    port='COM13',  # Change to your serial port
    baudrate=115200,
    timeout=1
)

# Check if the serial port is open
if ser.is_open:
    print(f"Connected to {ser.portstr}")  # Output success message if the connection is successful
else:
    print("Failed to connect to the serial port.")  # Output failure message if the connection fails
    exit()  # Exit the program

# Define the headers for the CSV file
headers = ["F1 415nm", "F2 445nm", "F3 480nm", "F4 515nm", "F5 555nm", "F6 590nm", "F7 630nm", "F8 680nm",
           "Clear", "Near IR", "Voltage1", "Voltage2", "Voltage3", "Voltage4", "Voltage5", "Voltage6", "Voltage7",
           "Voltage8", "Time"]

# If the file does not exist, create it and write the headers
if not os.path.exists(file_path):
    pd.DataFrame(columns=headers).to_csv(file_path, index=False)

# Define the function to read sensor data
def read_sensor_data(ser):
    line = ser.readline().decode('utf-8').strip()  # Read a line of data from the serial port
    if line:
        data = line.split(',')  # Split the data by commas
        if len(data) == 18:  # Check if the data length is 18
            try:
                return list(map(float, data))  # Convert the data to floating-point numbers
            except ValueError as e:
                print(f"ValueError: {e} - received data: {data}")  # Print error if data conversion fails
                return None
    return None

# Define the function to adjust LED voltages
def adjust_leds(ser, led_voltages):
    ser.reset_input_buffer()  # Clear the input buffer
    ser.write("set\n".encode('utf-8'))  # Send the "set" command to Arduino
    time.sleep(0.1)  # Wait for Arduino to process the command
    ser.write(f"{','.join(map(str, led_voltages))}\n".encode('utf-8'))  # Send the LED voltages
    time.sleep(0.1)  # Wait for Arduino to process the voltages

# Define the function to read the spectrum data
def read_spectrum(ser):
    ser.reset_input_buffer()  # Clear the input buffer
    ser.write("read\n".encode('utf-8'))  # Send the "read" command to Arduino
    time.sleep(1)  # Wait for data to be read
    return read_sensor_data(ser)  # Return the sensor data

# Define the voltage ranges and step size for each LED
led_voltage_ranges = [
    (2.4, 3.0),  # Voltage range for LED1
    (1.6, 1.98), # Voltage range for LED2
    (1.64, 2.06),  # Voltage range for LED3
    (2.1, 2.80),  # Voltage range for LED4
    (2.35, 2.77),  # Voltage range for LED5
    (2.4, 3.05),  # Voltage range for LED6
    (1.7, 2.0),  # Voltage range for LED7
    (2.8, 3.2)   # Voltage range for LED8
]
step_size = 0.01  # Step size for voltage increment

# Loop through each LED's voltage range
for led_index, (start, end) in enumerate(led_voltage_ranges):
    if start != end:  # If the start and end voltages are different
        current_voltage = start  # Start from the initial voltage

        while current_voltage <= end:
            led_voltages = [0] * 8  # Initialize a list with 8 elements, all set to 0
            led_voltages[led_index] = round(current_voltage, 2)  # Only change the specified LED voltage

            # Adjust the LED voltages
            adjust_leds(ser, led_voltages)
            time.sleep(3)  # Wait for 3 seconds to allow the voltage to stabilize

            # Read the spectrum data
            sensor_data = read_spectrum(ser)
            print(f"Received sensor data: {sensor_data}")  # Print the received sensor data

            if sensor_data and len(sensor_data) == 18:
                current_spectrum = sensor_data[:10]  # Extract the first 10 spectrum values

                # Extract LED voltages and spectrum data
                sensor_data_trimmed = sensor_data[:10]  # Spectrum data
                sensor_data_trimmed.extend(led_voltages)  # Add LED voltage data
                sensor_data_trimmed.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))  # Add the current time

                # Create a DataFrame and write it to the CSV file
                df = pd.DataFrame([sensor_data_trimmed], columns=headers)
                df.to_csv(file_path, mode='a', header=False, index=False)  # Append to the CSV file
            else:
                print("Failed to receive sensor data or data length is incorrect.")  # Print error if data is invalid

            current_voltage += step_size  # Increment the voltage by the step size

# Close the serial port connection
ser.close()

# Call an external function to set the LED voltage to zero
set_zero.set_led_voltage_to_zero('COM13')
