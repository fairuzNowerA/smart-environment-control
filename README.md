# 🌡️ AI-Powered Smart Environment Control System

An end-to-end Machine Learning pipeline that ingests real-time sensor data and predicts optimal control states for automated environmental management.

## Features

- **Real-time sensor data ingestion** (DHT22 temperature/humidity, BME280 environmental)
- **Feature engineering & statistical preprocessing** using Pandas and NumPy
- **Predictive control algorithm** that dynamically adjusts HVAC, humidifier, and ventilation
- **Model training pipeline** with scikit-learn classification models
- **Live dashboard loop** showing sensor readings, predictions, and control actions

## Architecture

```
Sensors → Data Ingestion → Feature Engineering → ML Model → Control Algorithm → Actuators
```

## Quick Start

```bash
# Clone the repository
git clone https://github.com/<your-username>/smart-environment-control.git
cd smart-environment-control

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train the model
python -m src.train_model

# Run the control system
python app.py
```
## Tech Stack

- Python 3.9+
- scikit-learn (Random Forest Classifier)
- Pandas & NumPy
- joblib (model serialization)

## License

MIT