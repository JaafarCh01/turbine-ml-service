import asyncio
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Optional
import joblib
import os

from app.schemas.turbine_schemas import (
    TurbinePredictionRequest, 
    TurbinePredictionResponse,
    RiskFactor,
    SensorData
)
from app.models.turbine_model import TurbineFailureModel
from app.utils.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)

class PredictionService:
    """Main service for turbine failure predictions"""
    
    def __init__(self):
        self.model: Optional[TurbineFailureModel] = None
        self.feature_engineer: Optional[FeatureEngineer] = None
        self.model_version = "1.0.0"
        self.is_initialized = False
        
    async def initialize(self):
        """Initialize the prediction service"""
        try:
            logger.info("Initializing Prediction Service...")
            
            # Initialize feature engineer
            self.feature_engineer = FeatureEngineer()
            
            # Initialize and load model
            self.model = TurbineFailureModel()
            await self.model.load_or_create_model()
            
            self.is_initialized = True
            logger.info("Prediction Service initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Prediction Service: {e}")
            raise
    
    async def get_model_status(self) -> str:
        """Get current model status"""
        if not self.is_initialized:
            return "not_initialized"
        if not self.model or not self.model.is_loaded():
            return "model_not_loaded"
        return "ready"
    
    async def predict_failure(self, request: TurbinePredictionRequest) -> TurbinePredictionResponse:
        """Predict failure for a single turbine"""
        if not self.is_initialized or not self.model:
            raise RuntimeError("Prediction service not initialized")
        
        try:
            # Feature engineering
            features = await self._extract_features(request)
            
            # Make prediction
            prediction_result = await self.model.predict(features)
            
            # Process results
            response = await self._process_prediction_result(
                request.turbine_info.id,
                prediction_result,
                features
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Prediction failed for turbine {request.turbine_info.id}: {e}")
            raise
    
    async def predict_batch_failures(self, requests: List[TurbinePredictionRequest]) -> List[TurbinePredictionResponse]:
        """Predict failures for multiple turbines"""
        if not self.is_initialized or not self.model:
            raise RuntimeError("Prediction service not initialized")
        
        try:
            # Process all requests concurrently
            tasks = [self.predict_failure(request) for request in requests]
            predictions = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Filter out exceptions and log them
            valid_predictions = []
            for i, prediction in enumerate(predictions):
                if isinstance(prediction, Exception):
                    logger.error(f"Failed to predict for turbine {requests[i].turbine_info.id}: {prediction}")
                else:
                    valid_predictions.append(prediction)
            
            return valid_predictions
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {e}")
            raise
    
    async def retrain_model(self) -> dict:
        """Trigger model retraining"""
        if not self.model:
            raise RuntimeError("Model not initialized")
        
        try:
            logger.info("Starting model retraining...")
            result = await self.model.retrain()
            logger.info("Model retraining completed")
            return result
            
        except Exception as e:
            logger.error(f"Model retraining failed: {e}")
            raise
    
    async def _extract_features(self, request: TurbinePredictionRequest) -> pd.DataFrame:
        """Extract features from turbine request"""
        if not self.feature_engineer:
            raise RuntimeError("Feature engineer not initialized")
        
        return await self.feature_engineer.extract_features(request)
    
    async def _process_prediction_result(
        self, 
        turbine_id: str, 
        prediction_result: dict,
        features: pd.DataFrame
    ) -> TurbinePredictionResponse:
        """Process raw prediction result into response format"""
        
        failure_probability = float(prediction_result['failure_probability'])
        
        # Determine risk level
        if failure_probability >= 0.8:
            risk_level = "CRITICAL"
        elif failure_probability >= 0.6:
            risk_level = "HIGH"
        elif failure_probability >= 0.3:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        # Calculate days to failure (rough estimate)
        days_to_failure = None
        predicted_failure_date = None
        if failure_probability > 0.5:
            # Simple heuristic: higher probability = sooner failure
            days_to_failure = int(30 * (1 - failure_probability))
            predicted_failure_date = datetime.utcnow() + timedelta(days=days_to_failure)
        
        # Extract risk factors from feature importance
        risk_factors = await self._extract_risk_factors(
            prediction_result.get('feature_importance', {}),
            features
        )
        
        # Generate recommendations
        recommendations = await self._generate_recommendations(risk_level, risk_factors)
        
        return TurbinePredictionResponse(
            turbine_id=turbine_id,
            failure_probability=failure_probability,
            risk_level=risk_level,
            confidence_score=float(prediction_result.get('confidence', 0.8)),
            predicted_failure_date=predicted_failure_date,
            days_to_failure=days_to_failure,
            risk_factors=risk_factors,
            recommendations=recommendations,
            model_version=self.model_version
        )
    
    async def _extract_risk_factors(self, feature_importance: dict, features: pd.DataFrame) -> List[RiskFactor]:
        """Extract risk factors from feature importance"""
        risk_factors = []
        
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        
        # Take top 5 most important features
        for feature_name, importance in sorted_features[:5]:
            if feature_name in features.columns:
                feature_value = features[feature_name].iloc[0] if not features.empty else 0
                
                # Normalize feature value to 0-1 scale (simplified)
                normalized_value = min(max(float(feature_value) / 100, 0), 1)
                
                risk_factor = RiskFactor(
                    factor=feature_name,
                    value=normalized_value,
                    importance=float(importance),
                    description=self._get_risk_factor_description(feature_name, feature_value)
                )
                risk_factors.append(risk_factor)
        
        return risk_factors
    
    def _get_risk_factor_description(self, feature_name: str, value: float) -> str:
        """Generate human-readable description for risk factors"""
        descriptions = {
            'temperature': f"Temperature reading: {value:.1f}°C",
            'vibration_level': f"Vibration level: {value:.2f} mm/s",
            'power_output': f"Power output: {value:.1f} kW",
            'days_since_maintenance': f"{int(value)} days since last maintenance",
            'temperature_trend': f"Temperature trend over time",
            'vibration_trend': f"Vibration trend analysis"
        }
        
        return descriptions.get(feature_name, f"{feature_name}: {value:.2f}")
    
    async def _generate_recommendations(self, risk_level: str, risk_factors: List[RiskFactor]) -> List[str]:
        """Generate maintenance recommendations based on risk assessment"""
        recommendations = []
        
        if risk_level == "CRITICAL":
            recommendations.append("URGENT: Schedule immediate maintenance inspection")
            recommendations.append("Consider shutting down turbine until inspection")
        elif risk_level == "HIGH":
            recommendations.append("Schedule maintenance within next 7 days")
            recommendations.append("Increase monitoring frequency")
        elif risk_level == "MEDIUM":
            recommendations.append("Schedule maintenance within next 30 days")
            recommendations.append("Monitor key parameters closely")
        else:
            recommendations.append("Continue normal operation")
            recommendations.append("Next scheduled maintenance as planned")
        
        # Add specific recommendations based on risk factors
        for factor in risk_factors[:3]:  # Top 3 risk factors
            if factor.importance > 0.3:
                if 'temperature' in factor.factor.lower():
                    recommendations.append("Check cooling system and thermal sensors")
                elif 'vibration' in factor.factor.lower():
                    recommendations.append("Inspect bearings and rotor balance")
                elif 'power' in factor.factor.lower():
                    recommendations.append("Check electrical systems and generator")
        
        return recommendations 