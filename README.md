# Turbine Failure Prediction ML Service

FastAPI-based machine learning service for predicting turbine failures using sensor data and maintenance history.

## Features

- **Real-time Predictions**: Single turbine failure probability prediction
- **Batch Processing**: Multiple turbines prediction in one request
- **Feature Engineering**: Advanced sensor data processing and historical analysis
- **Model Management**: Automatic model loading, training, and retraining
- **REST API**: Full RESTful API with OpenAPI documentation

## Quick Start

### Prerequisites

- Python 3.11+
- pip or conda

### Installation

1. **Clone and navigate to the service directory:**
   ```bash
   cd turbine-ml-service
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the service:**
   ```bash
   python -m uvicorn app.main:app --reload --port 8001
   ```

4. **Access the API:**
   - API: http://localhost:8001
   - Interactive docs: http://localhost:8001/docs
   - Health check: http://localhost:8001/health

### Using Docker

1. **Build the image:**
   ```bash
   docker build -t turbine-ml-service .
   ```

2. **Run the container:**
   ```bash
   docker run -p 8001:8001 turbine-ml-service
   ```

## API Endpoints

### Core Endpoints

- `GET /` - Service information
- `GET /health` - Health check and model status
- `POST /predict/failure` - Single turbine failure prediction
- `POST /predict/batch` - Batch turbine failure predictions
- `POST /retrain` - Trigger model retraining

### Example Request

```json
{
  "turbine_info": {
    "id": "turbine-001",
    "name": "Turbine Alpha",
    "location": "Wind Farm A",
    "status": "ACTIVE",
    "installation_date": "2020-01-15T00:00:00Z",
    "last_maintenance": "2024-01-10T00:00:00Z"
  },
  "current_sensor_data": {
    "timestamp": "2024-01-20T12:00:00Z",
    "temperature": 85.5,
    "vibration_level": 3.2,
    "power_output": 1850.0,
    "wind_speed": 12.5,
    "rotation_speed": 28.5,
    "pressure": 1.15,
    "humidity": 65.0
  },
  "maintenance_history": {
    "maintenance_count_30d": 0,
    "maintenance_count_90d": 1,
    "days_since_last_maintenance": 10,
    "avg_maintenance_interval": 45.0
  }
}
```

### Example Response

```json
{
  "turbine_id": "turbine-001",
  "failure_probability": 0.23,
  "risk_level": "LOW",
  "confidence_score": 0.87,
  "predicted_failure_date": null,
  "days_to_failure": null,
  "risk_factors": [
    {
      "factor": "temperature",
      "value": 0.855,
      "importance": 0.34,
      "description": "Temperature reading: 85.5°C"
    }
  ],
  "recommendations": [
    "Continue normal operation",
    "Next scheduled maintenance as planned"
  ],
  "model_version": "1.0.0",
  "prediction_timestamp": "2024-01-20T12:05:00Z"
}
```

## Model Features

The ML model uses the following features for prediction:

### Sensor Data Features
- Temperature (°C)
- Vibration level (mm/s)
- Power output (kW)
- Wind speed (m/s)
- Rotation speed (RPM)
- System pressure (bar)
- Humidity (%)

### Engineered Features
- Rolling averages and trends
- Power efficiency metrics
- Maintenance risk scores
- Operational stability indicators

### Risk Levels
- **LOW** (0.0 - 0.3): Normal operation
- **MEDIUM** (0.3 - 0.6): Increased monitoring
- **HIGH** (0.6 - 0.8): Schedule maintenance soon
- **CRITICAL** (0.8 - 1.0): Immediate attention required

## Development

### Project Structure

```
turbine-ml-service/
├── app/
│   ├── main.py                 # FastAPI application
│   ├── models/
│   │   └── turbine_model.py    # ML model class
│   ├── services/
│   │   └── prediction_service.py # Prediction service
│   ├── schemas/
│   │   ├── turbine_schemas.py  # Request/response models
│   │   └── health_schemas.py   # Health check models
│   └── utils/
│       └── feature_engineering.py # Feature processing
├── data/
│   └── models/                 # Saved ML models
├── requirements.txt
├── Dockerfile
└── README.md
```

### Running Tests

```bash
pytest tests/
```

### Model Training

The service automatically creates and trains a model with mock data on first startup. For production:

1. Replace mock data generation with real historical data
2. Implement proper data pipeline
3. Set up automated retraining schedule

## Integration with Laravel Backend

The service is designed to integrate with the existing Laravel backend:

1. Laravel fetches turbine and sensor data
2. Laravel calls ML service API endpoints
3. Predictions are stored in Laravel database
4. Frontend displays predictions and alerts

## Configuration

Environment variables:

- `MODEL_PATH`: Path to store ML models (default: `data/models/`)
- `LOG_LEVEL`: Logging level (default: `INFO`)
- `API_PORT`: API port (default: `8001`)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes and add tests
4. Submit a pull request

## License

MIT License 