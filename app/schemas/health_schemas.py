from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional

class HealthResponse(BaseModel):
    """Health check response model"""
    status: str = Field(..., description="Service status: healthy, unhealthy")
    timestamp: datetime = Field(..., description="Health check timestamp")
    model_status: str = Field(..., description="ML model status")
    version: str = Field(..., description="API version")
    error: Optional[str] = Field(None, description="Error message if unhealthy")
    
class ModelStatus(BaseModel):
    """ML model status information"""
    is_loaded: bool = Field(..., description="Whether model is loaded")
    model_version: str = Field(..., description="Current model version")
    last_trained: Optional[datetime] = Field(None, description="Last training timestamp")
    training_accuracy: Optional[float] = Field(None, description="Model training accuracy")
    features_count: Optional[int] = Field(None, description="Number of features used") 