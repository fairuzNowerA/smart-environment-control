"""Package setup for AtmosphereML."""

from setuptools import setup, find_packages

setup(
    name="AtmosphereML",
    version="2.0.0",
    description="AI-Powered Smart Environment Control System",
    author="AtmosphereML Team",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "joblib>=1.3.0",
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "websockets>=12.0",
        "pydantic>=2.5.0",
        "python-dotenv>=1.0.0",
        "structlog>=23.2.0",
        "prometheus_client>=0.19.0",
    ],
    extras_require={
        "ml": ["xgboost>=2.0.0", "lightgbm>=4.0.0", "optuna>=3.4.0"],
        "hardware": [
            "RPi.GPIO>=0.7.1",
            "adafruit-circuitpython-dht>=3.7.0",
            "adafruit-circuitpython-bme280>=2.6.0",
            "smbus2>=0.4.0",
            "spidev>=3.6",
        ],
        "test": ["pytest>=7.4.0", "pytest-asyncio>=0.21.0", "pytest-cov>=4.1.0", "httpx>=0.25.0"],
    },
    entry_points={
        "console_scripts": [
            "atmosphere=app:main",
        ],
    },
)