from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn
from datetime import datetime
import logging

# Import our modules (we'll create these)
from app.services.prediction_service import PredictionService
from app.schemas.turbine_schemas import TurbinePredictionRequest, TurbinePredictionResponse
from app.schemas.health_schemas import HealthResponse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variable to store our ML service
prediction_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global prediction_service
    logger.info("Starting up Turbine ML Service...")
    prediction_service = PredictionService()
    await prediction_service.initialize()
    logger.info("ML Service initialized successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Turbine ML Service...")

# Create FastAPI app
app = FastAPI(
    title="Turbine Failure Prediction API",
    description="ML-powered API for predicting turbine failures",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],  # React dev servers
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "service": "Turbine Failure Prediction API",
        "version": "1.0.0",
        "status": "running",
        "timestamp": datetime.utcnow().isoformat()
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        model_status = await prediction_service.get_model_status() if prediction_service else "not_initialized"
        return HealthResponse(
            status="healthy",
            timestamp=datetime.utcnow(),
            model_status=model_status,
            version="1.0.0"
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            timestamp=datetime.utcnow(),
            model_status="error",
            version="1.0.0",
            error=str(e)
        )

@app.post("/predict/failure", response_model=TurbinePredictionResponse)
async def predict_failure(request: TurbinePredictionRequest):
    """Predict failure probability for a single turbine"""
    try:
        if not prediction_service:
            raise HTTPException(status_code=503, detail="Prediction service not initialized")
        
        prediction = await prediction_service.predict_failure(request)
        return prediction
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=list[TurbinePredictionResponse])
async def predict_batch_failures(requests: list[TurbinePredictionRequest]):
    """Predict failure probability for multiple turbines"""
    try:
        if not prediction_service:
            raise HTTPException(status_code=503, detail="Prediction service not initialized")
        
        predictions = await prediction_service.predict_batch_failures(requests)
        return predictions
    
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.post("/retrain")
async def retrain_model():
    """Trigger model retraining"""
    try:
        if not prediction_service:
            raise HTTPException(status_code=503, detail="Prediction service not initialized")
        
        result = await prediction_service.retrain_model()
        return {"status": "success", "message": "Model retraining initiated", "details": result}
    
    except Exception as e:
        logger.error(f"Model retraining failed: {e}")
        raise HTTPException(status_code=500, detail=f"Retraining failed: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info"
    ) 