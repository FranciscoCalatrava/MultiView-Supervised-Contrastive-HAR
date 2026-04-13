datasets = {
    "DSADS": {
        # DSADS has five IMU locations. Each one has 3 sensor types (acc, gyro, mag)
        # with 3 axes each → 9 columns per IMU.
        "T":  list(range(0, 9)),      # Indices 0-8 for T (trunk)
        "RA": list(range(9, 18)),      # Indices 9-17 for right arm
        "LA": list(range(18, 27)),     # Indices 18-26 for left arm
        "RL": list(range(27, 36)),     # Indices 27-35 for right leg
        "LL": list(range(36, 45)),     # Indices 36-44 for left leg
        # The final column "activityID" is at index 45 but is not part of the sensor data.
    },
    "HAR70PLUS": {
        # HAR70PLUS has two sensor locations.
        "back":   list(range(0, 3)),   # back_x, back_y, back_z → indices 0-2
        "thigh":  list(range(3, 6)),   # thigh_x, thigh_y, thigh_z → indices 3-5
        # "activityID" is at index 6.
    },
    "HARTH": {
        # HARTH is similar to HAR70PLUS, but the label is called "label".
        "back":   list(range(0, 3)),   # indices 0-2
        "thigh":  list(range(3, 6)),   # indices 3-5
        # "label" is at index 6.
    },
    "MHEALTH": {
        # MHEALTH has three sensors, with some sensors giving multiple modalities.
        "chest_sensor":          list(range(0, 3)),   # acceleration: indices 0-2
        "left_ankle_sensor":     list(range(3, 9)),   # acceleration (3-5) and gyro (6-8)
        "right_lower_arm_sensor": list(range(9, 15)),  # acceleration (9-11) and gyro (12-14)
        # "activityID" is at index 15.
    },
    "MOTIONSENSE": {
        # MOTIONSENSE is a single IMU with 3 acceleration + 3 gyro readings.
        "imu": list(range(0, 6)),  # indices 0-5
    },
    "OPPORTUNITY": {
        "BACK": list(range(0, 6)),   # Columns 0-5: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
        "RUA":  list(range(6, 12)),  # Columns 6-11
        "RLA":  list(range(12, 18)), # Columns 12-17
        "LUA":  list(range(18, 24)), # Columns 18-23
        "LLA":  list(range(24, 30))  # Columns 24-29
    }
}



# For demonstration, you can print the dictionary:
import pprint
pprint.pprint(datasets)