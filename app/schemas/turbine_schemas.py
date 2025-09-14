from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum

class TurbineStatus(str, Enum):
    ACTIVE = "ACTIVE"
    MAINTENANCE = "MAINTENANCE"
    INACTIVE = "INACTIVE"

class SensorData(BaseModel):
    """Turbine sensor data model"""
    timestamp: datetime
    temperature: float = Field(..., description="Temperature in Celsius")
    vibration_level: float = Field(..., description="Vibration level in mm/s")
    power_output: float = Field(..., description="Power output in kW")
    wind_speed: float = Field(..., description="Wind speed in m/s")
    rotation_speed: float = Field(..., description="Rotor rotation speed in RPM")
    pressure: float = Field(..., description="System pressure in bar")
    humidity: float = Field(..., description="Humidity percentage")

class TurbineInfo(BaseModel):
    """Basic turbine information"""
    id: str = Field(..., description="Turbine UUID")
    name: str = Field(..., description="Turbine name")
    location: str = Field(..., description="Turbine location")
    status: TurbineStatus = Field(..., description="Current turbine status")
    installation_date: Optional[datetime] = Field(None, description="Installation date")
    last_maintenance: Optional[datetime] = Field(None, description="Last maintenance date")

class MaintenanceHistory(BaseModel):
    """Maintenance history data"""
    maintenance_count_30d: int = Field(0, description="Maintenance count in last 30 days")
    maintenance_count_90d: int = Field(0, description="Maintenance count in last 90 days")
    days_since_last_maintenance: int = Field(0, description="Days since last maintenance")
    avg_maintenance_interval: float = Field(0, description="Average days between maintenance")

class TurbinePredictionRequest(BaseModel):
    """Request model for turbine failure prediction"""
    turbine_info: TurbineInfo
    current_sensor_data: SensorData
    historical_sensor_data: List[SensorData] = Field(
        default_factory=list, 
        description="Historical sensor data (last 30 days recommended)"
    )
    maintenance_history: MaintenanceHistory

class RiskFactor(BaseModel):
    """Individual risk factor"""
    factor: str = Field(..., description="Risk factor name")
    value: float = Field(..., description="Risk factor value (0-1)")
    importance: float = Field(..., description="Feature importance (0-1)")
    description: str = Field(..., description="Human-readable description")

class TurbinePredictionResponse(BaseModel):
    """Response model for turbine failure prediction"""
    model_config = {"protected_namespaces": ()}
    
    turbine_id: str = Field(..., description="Turbine UUID")
    failure_probability: float = Field(..., description="Failure probability (0-1)")
    risk_level: str = Field(..., description="Risk level: LOW, MEDIUM, HIGH, CRITICAL")
    confidence_score: float = Field(..., description="Model confidence (0-1)")
    predicted_failure_date: Optional[datetime] = Field(None, description="Estimated failure date")
    days_to_failure: Optional[int] = Field(None, description="Estimated days to failure")
    risk_factors: List[RiskFactor] = Field(default_factory=list, description="Contributing risk factors")
    recommendations: List[str] = Field(default_factory=list, description="Maintenance recommendations")
    model_version: str = Field(..., description="ML model version used")
    prediction_timestamp: datetime = Field(default_factory=datetime.utcnow, description="Prediction timestamp")

class BatchPredictionRequest(BaseModel):
    """Batch prediction request"""
    turbines: List[TurbinePredictionRequest] = Field(..., description="List of turbines to predict")

class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""
    predictions: List[TurbinePredictionResponse] = Field(..., description="List of predictions")
    total_count: int = Field(..., description="Total number of predictions")
    high_risk_count: int = Field(..., description="Number of high-risk turbines")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds") 