import requests
import json
import time
import random
import numpy as np

# --- CONFIGURATION ---
SERVER_URL = 'http://127.0.0.1:5000'
SIMULATED_USERNAME = "testuser1"
# Simulate sensor readings at 50Hz (50 readings per second)
DATA_SEND_DELAY = 1 / 50 

# **NEW**: Scaling factor to make simulated data match the AI's training data.
# Raw sensor data is often scaled to a smaller range (e.g., -1 to 1) during training.
# We will apply a simple division to simulate this.
ACCEL_SCALE_FACTOR = 8.0 
GYRO_SCALE_FACTOR = 500.0

# --- REALISTIC DATA TEMPLATES ---
class ActivityTemplates:
    WALKING = {
        'accel_x': (0.8, 1.2), 'accel_y': (-0.2, 0.2), 'accel_z': (-0.3, 0.3),
        'gyro_x': (-30, 30), 'gyro_y': (-30, 30), 'gyro_z': (-30, 30),
        'hr': (75, 95), 'spo2': (97, 99), 'temp': (36.6, 37.1)
    }
    SITTING = {
        'accel_x': (0.0, 0.1), 'accel_y': (-0.1, 0.1), 'accel_z': (0.9, 1.1),
        'gyro_x': (-5, 5), 'gyro_y': (-5, 5), 'gyro_z': (-5, 5),
        'hr': (60, 75), 'spo2': (98, 99), 'temp': (36.5, 37.0)
    }
    FALL_SEQUENCE = [
        {'accel_x': (0.5, 1.5), 'accel_y': (-1.0, 1.0), 'accel_z': (-1.0, 1.0), 'gyro_x': (-100, 100), 'gyro_y': (-100, 100), 'gyro_z': (-100, 100), 'duration': 25},
        {'accel_x': (-3.0, 3.0), 'accel_y': (-3.0, 3.0), 'accel_z': (-3.0, 3.0), 'gyro_x': (-300, 300), 'gyro_y': (-300, 300), 'gyro_z': (-300, 300), 'duration': 10},
        {'accel_x': (0.8, 1.2), 'accel_y': (0.0, 0.2), 'accel_z': (-0.2, 0.2), 'gyro_x': (-2, 2), 'gyro_y': (-2, 2), 'gyro_z': (-2, 2), 'duration': 100}
    ]

# --- CORE FUNCTIONS ---
def generate_reading(template, vitals_mode="normal"):
    """Generates a single, realistic, and SCALED sensor reading from a template."""
    reading = {
        # **MODIFIED**: All raw values are now divided by the scale factor
        'accel_x': random.uniform(*template['accel_x']) / ACCEL_SCALE_FACTOR,
        'accel_y': random.uniform(*template['accel_y']) / ACCEL_SCALE_FACTOR,
        'accel_z': random.uniform(*template['accel_z']) / ACCEL_SCALE_FACTOR,
        'gyro_x': random.uniform(*template['gyro_x']) / GYRO_SCALE_FACTOR,
        'gyro_y': random.uniform(*template['gyro_y']) / GYRO_SCALE_FACTOR,
        'gyro_z': random.uniform(*template['gyro_z']) / GYRO_SCALE_FACTOR,
    }
    if vitals_mode == "normal":
        reading['heart_rate'] = random.randint(*template['hr'])
        reading['spo2'] = random.randint(*template['spo2'])
        reading['body_temp'] = round(random.uniform(*template['temp']), 1)
    elif vitals_mode == "critical_alert":
        reading['heart_rate'] = random.randint(130, 150)
        reading['spo2'] = random.randint(88, 91)
        reading['body_temp'] = round(random.uniform(37.5, 38.5), 1)
    elif vitals_mode == "fall_shock":
        reading['heart_rate'] = random.randint(110, 130)
        reading['spo2'] = random.randint(92, 95)
        reading['body_temp'] = round(random.uniform(36.8, 37.3), 1)

    return reading

def generate_stream(template, duration_readings, vitals_mode="normal"):
    """Generates a stream of readings for a given duration."""
    return [generate_reading(template, vitals_mode) for _ in range(duration_readings)]

def send_data_stream(stream):
    """Sends a stream of data to the server with realistic timing."""
    print("\n--- Starting Data Transmission ---")
    for i, reading in enumerate(stream, 1):
        try:
            reading['username'] = SIMULATED_USERNAME
            response = requests.post(f"{SERVER_URL}/data", json=reading)
            if response.status_code == 200:
                print(f"Sent reading #{i}/{len(stream)} for user '{SIMULATED_USERNAME}'...", end='\r')
            else:
                print(f"\nERROR: Server returned status {response.status_code}. Aborting.")
                break
        except requests.exceptions.ConnectionError:
            print("\nERROR: Could not connect to the backend server. Is it running?")
            return
        time.sleep(DATA_SEND_DELAY)
    print("\n--- Data Transmission Complete ---\n")

def get_server_status():
    """Fetches and prints the current status from the server."""
    try:
        response = requests.get(f"{SERVER_URL}/status/{SIMULATED_USERNAME}")
        if response.status_code == 200:
            status = response.json()
            print("\n--- Current System Status ---")
            print(f"Fall Detection: {status['fall_detection']['prediction_text']}")
            print(f"Vitals Alert:   {status['vitals_monitoring']['alert']['status']} - {status['vitals_monitoring']['alert']['message']}")
            print(f"Live Vitals:    HR: {status['vitals_monitoring']['latest_readings'].get('heart_rate', 'N/A')} bpm, "
                  f"SpO2: {status['vitals_monitoring']['latest_readings'].get('spo2', 'N/A')}%, "
                  f"Temp: {status['vitals_monitoring']['latest_readings'].get('body_temp', 'N/A')}°C")
            print("---------------------------\n")
        else:
             print(f"Error getting status: {response.status_code} - {response.text}")
    except requests.exceptions.ConnectionError:
        print("\nERROR: Could not connect to the backend server to get status.")

def reset_server_state():
    """Resets the server's state for a clean test."""
    try:
        response = requests.post(f"{SERVER_URL}/reset")
        if response.status_code == 200:
            print("\n>>> Server state has been reset. <<<")
        else:
            print(f"\nERROR: Server responded to reset with status {response.status_code}")
    except requests.exceptions.ConnectionError:
        pass

# --- MAIN SIMULATION LOOP ---
if __name__ == '__main__':
    print(f"--- SECC Backend Test Simulator ---")
    print(f"Targeting server: {SERVER_URL}")
    print(f"Simulating data for user: '{SIMULATED_USERNAME}'")
    print("IMPORTANT: Ensure a user with this username is registered on the website.")
    
    while True:
        print("\nSelect a simulation scenario:")
        print("  1. Normal Activity (Walking & Sitting)")
        print("  2. Realistic Fall Event (Walk -> Stumble -> Fall)")
        print("  3. Vitals Alert (Normal walking with a sudden vitals drop)")
        print("  4. Continuous Live Simulation (Cycles through activities, may have random events)")
        print("  5. Check Server Status Now")
        print("  6. **RESET SERVER STATE**")
        print("  7. Exit")
        choice = input("Enter your choice: ")
        
        if choice == '1':
            print("\nSimulating 10 seconds of walking followed by 10 seconds of sitting...")
            stream = generate_stream(ActivityTemplates.WALKING, 500) + generate_stream(ActivityTemplates.SITTING, 500)
            send_data_stream(stream)
        
        elif choice == '2':
            print("\nSimulating a realistic fall event...")
            stream = generate_stream(ActivityTemplates.WALKING, 150) 
            for part in ActivityTemplates.FALL_SEQUENCE:
                stream += generate_stream(part, part['duration'], "fall_shock")
            send_data_stream(stream)

        elif choice == '3':
            print("\nSimulating a critical vitals alert during normal activity...")
            stream = generate_stream(ActivityTemplates.WALKING, 400, "normal") + generate_stream(ActivityTemplates.WALKING, 100, "critical_alert")
            send_data_stream(stream)

        elif choice == '4':
            print("\nStarting continuous live simulation. Press CTRL+C to stop.")
            try:
                while True:
                    activity = random.choice([ActivityTemplates.WALKING, ActivityTemplates.SITTING])
                    duration = random.randint(200, 400)
                    print(f"\nSimulating {'Walking' if activity == ActivityTemplates.WALKING else 'Sitting'} for {duration/50:.1f} seconds...")
                    
                    if random.random() < 0.05:
                        print("!!! An event will be triggered during this cycle !!!")
                        event_type = random.choice(['fall', 'vitals'])
                        if event_type == 'fall':
                             stream = generate_stream(activity, duration - 135) + generate_stream(ActivityTemplates.FALL_SEQUENCE[0], 25, "fall_shock") + generate_stream(ActivityTemplates.FALL_SEQUENCE[1], 10, "fall_shock") + generate_stream(ActivityTemplates.FALL_SEQUENCE[2], 100, "critical_alert")
                        else:
                             stream = generate_stream(activity, duration - 50) + generate_stream(activity, 50, "critical_alert")
                    else:
                        stream = generate_stream(activity, duration)

                    send_data_stream(stream)
                    time.sleep(2)
            except KeyboardInterrupt:
                print("\nContinuous simulation stopped.")

        elif choice == '5':
            get_server_status()

        elif choice == '6':
            reset_server_state()

        elif choice == '7':
            print("Exiting simulator.")
            break
        else:
            print("Invalid choice. Please try again.")

        if choice in ['1', '2', '3', '4']:
            print(">>> Simulation complete. Checking final server status...")
            get_server_status()
