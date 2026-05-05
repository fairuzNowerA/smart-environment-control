"""
Configuration constants for the Smart Environment Control System.
"""

# --- Sensor Ranges ---
DHT22_TEMP_RANGE = (10.0, 45.0)      # °C
DHT22_HUMIDITY_RANGE = (20.0, 90.0)   # %RH
BME280_PRESSURE_RANGE = (950.0, 1050.0)  # hPa
BME280_GAS_RESISTANCE_RANGE = (10000, 500000)  # Ohms (air quality proxy)

# --- Comfort Thresholds ---
IDEAL_TEMP = (20.0, 25.0)
IDEAL_HUMIDITY = (40.0, 60.0)
IDEAL_PRESSURE = (1000.0, 1025.0)

# --- Feature Engineering ---
ROLLING_WINDOW = 5  # Number of recent readings for rolling statistics

# --- Model ---
MODEL_PATH = "data/environment_model.joblib"
SCALER_PATH = "data/scaler.joblib"
LABEL_ENCODER_PATH = "data/label_encoder.joblib"
TRAINING_SAMPLES = 5000

# --- Control States ---
CONTROL_STATES = [
    "IDLE",
    "COOLING",
    "HEATING",
    "HUMIDIFY",
    "DEHUMIDIFY",
    "VENTILATE",
    "COOLING_DEHUMIDIFY",
    "HEATING_HUMIDIFY",
]

# --- App ---
LOOP_INTERVAL_SECONDS = 2