import os
import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# 1. Configuration Settings
# -----------------------------------------------------------------------------
# Define the path to the dataset.
# IMPORTANT: Make sure the 'SisFall_dataset' folder is in the same directory
# as this script.
DATASET_PATH = 'SisFall_dataset'

# Define the parameters for our sliding windows.
# WINDOW_SIZE is the number of sensor readings in one chunk (e.g., 200 readings = 1 sec at 200Hz).
# STEP_SIZE is how many readings we slide the window forward.
WINDOW_SIZE = 200  # Corresponds to 1 second of data if sample rate is 200Hz
STEP_SIZE = 50     # Overlap of 150 readings between consecutive windows

# -----------------------------------------------------------------------------
# 2. Function to Create Sliding Windows
# -----------------------------------------------------------------------------
def create_windows(data, label):
    """
    Creates sliding windows from a given data file.
    """
    windows = []
    labels = []
    # Slide a window across the data
    for i in range(0, len(data) - WINDOW_SIZE, STEP_SIZE):
        # Extract the sensor data for the current window
        window_data = data[i:i + WINDOW_SIZE, :]
        windows.append(window_data)
        labels.append(label)
    return windows, labels

# -----------------------------------------------------------------------------
# 3. Main Data Processing Logic
# -----------------------------------------------------------------------------
def process_sisfall_dataset():
    """
    Loads, processes, and saves the SisFall dataset.
    """
    all_windows = []
    all_labels = []

    # Check if the dataset path exists
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Dataset directory not found at '{DATASET_PATH}'")
        print("Please download the SisFall dataset and place it in this directory.")
        return

    print("Starting dataset processing... This might take a while.")

    # The dataset is organized into folders for each subject (e.g., 'SA01', 'SE02')
    subject_folders = [f for f in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, f))]

    for subject in subject_folders:
        subject_path = os.path.join(DATASET_PATH, subject)
        files = os.listdir(subject_path)

        for file_name in files:
            # The label is in the filename. 'F' for Fall, 'D' for Daily Activity (ADL).
            if file_name.startswith('F'):
                label = 1  # 1 represents a Fall
            elif file_name.startswith('D'):
                label = 0  # 0 represents a Non-Fall (ADL)
            else:
                continue # Skip files that aren't falls or ADLs

            file_path = os.path.join(subject_path, file_name)

            try:
                # Load the data file. The SisFall .dat files are comma-separated.
                # We only need the accelerometer and gyroscope data.
                # Columns: Accel_X, Accel_Y, Accel_Z, Gyro_X, Gyro_Y, Gyro_Z
                df = pd.read_csv(file_path, header=None)
                # Select the first 6 columns for the sensors we need
                sensor_data = df.iloc[:, :6].values

                # Create windows from this file's data
                windows, labels = create_windows(sensor_data, label)
                all_windows.extend(windows)
                all_labels.extend(labels)

            except Exception as e:
                print(f"Error processing file {file_path}: {e}")

        print(f"Processed subject: {subject}")

    # Convert the lists of windows and labels into NumPy arrays
    X_data = np.array(all_windows)
    y_data = np.array(all_labels)

    # --- Important Final Step: Save the processed data ---
    # We save the data so we can quickly load it for model training later,
    # without having to re-process the raw files every time.
    np.save('X_data.npy', X_data)
    np.save('y_data.npy', y_data)

    print("\n-------------------------------------------")
    print("Dataset processing complete!")
    print(f"Shape of the training data (X): {X_data.shape}")
    print(f"Shape of the labels (y): {y_data.shape}")
    print("Data has been saved to X_data.npy and y_data.npy")
    print("-------------------------------------------")

# -----------------------------------------------------------------------------
# Run the main function when the script is executed
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    process_sisfall_dataset()
