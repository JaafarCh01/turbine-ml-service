import asyncio
import logging
import numpy as np
import pandas as pd
import joblib
import os
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class TurbineFailureModel:
    """ML Model for predicting turbine failures"""
    
    def __init__(self, model_path: str = "data/models/"):
        self.model_path = model_path
        self.model: Optional[RandomForestClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: Optional[list] = None
        self.model_version = "1.0.0"
        self.last_trained: Optional[datetime] = None
        self.training_metrics: Dict[str, float] = {}
        
        # Ensure model directory exists
        os.makedirs(model_path, exist_ok=True)
    
    def is_loaded(self) -> bool:
        """Check if model is loaded and ready"""
        return self.model is not None and self.scaler is not None
    
    async def load_or_create_model(self):
        """Load existing model or create a new one with mock data"""
        try:
            # Try to load existing model
            if await self._load_existing_model():
                logger.info("Loaded existing model")
                return
            
            # If no existing model, create and train a new one
            logger.info("No existing model found, creating new model with mock data")
            await self._create_and_train_model()
            
        except Exception as e:
            logger.error(f"Failed to load or create model: {e}")
            raise
    
    async def _load_existing_model(self) -> bool:
        """Load existing model from disk"""
        try:
            model_file = os.path.join(self.model_path, "turbine_failure_model.joblib")
            scaler_file = os.path.join(self.model_path, "scaler.joblib")
            metadata_file = os.path.join(self.model_path, "model_metadata.joblib")
            
            if not all(os.path.exists(f) for f in [model_file, scaler_file, metadata_file]):
                return False
            
            self.model = joblib.load(model_file)
            self.scaler = joblib.load(scaler_file)
            metadata = joblib.load(metadata_file)
            
            self.feature_names = metadata.get('feature_names', [])
            self.last_trained = metadata.get('last_trained')
            self.training_metrics = metadata.get('training_metrics', {})
            
            return True
            
        except Exception as e:
            logger.warning(f"Failed to load existing model: {e}")
            return False
    
    async def _create_and_train_model(self):
        """Create and train a new model with mock data"""
        try:
            # Generate mock training data
            X_train, y_train = await self._generate_mock_training_data()
            
            # Initialize model and scaler
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced'
            )
            self.scaler = StandardScaler()
            
            # Store feature names
            self.feature_names = X_train.columns.tolist()
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            
            # Train model
            self.model.fit(X_train_scaled, y_train)
            
            # Calculate training metrics
            y_pred = self.model.predict(X_train_scaled)
            self.training_metrics = {
                'accuracy': accuracy_score(y_train, y_pred),
                'precision': precision_score(y_train, y_pred),
                'recall': recall_score(y_train, y_pred),
                'f1_score': f1_score(y_train, y_pred)
            }
            
            self.last_trained = datetime.utcnow()
            
            # Save model
            await self._save_model()
            
            logger.info(f"Model trained successfully. Accuracy: {self.training_metrics['accuracy']:.3f}")
            
        except Exception as e:
            logger.error(f"Failed to create and train model: {e}")
            raise
    
    async def _generate_mock_training_data(self) -> Tuple[pd.DataFrame, np.ndarray]:
        """Generate mock training data for initial model"""
        np.random.seed(42)
        n_samples = 10000
        
        # Generate base sensor data
        data = {
            'temperature': np.random.normal(75, 15, n_samples),  # Normal around 75°C
            'vibration_level': np.random.exponential(2, n_samples),  # Exponential distribution
            'power_output': np.random.normal(2000, 300, n_samples),  # Normal around 2000kW
            'wind_speed': np.random.gamma(2, 3, n_samples),  # Gamma distribution
            'rotation_speed': np.random.normal(25, 5, n_samples),  # Normal around 25 RPM
            'pressure': np.random.normal(1.2, 0.2, n_samples),  # Normal around 1.2 bar
            'humidity': np.random.uniform(20, 80, n_samples),  # Uniform between 20-80%
            'days_since_maintenance': np.random.exponential(30, n_samples),  # Days since maintenance
        }
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Add derived features
        df['temperature_rolling_mean'] = df['temperature'].rolling(window=5, min_periods=1).mean()
        df['vibration_rolling_std'] = df['vibration_level'].rolling(window=5, min_periods=1).std().fillna(0)
        df['power_efficiency'] = df['power_output'] / (df['wind_speed'] + 1)
        df['maintenance_risk'] = np.minimum(df['days_since_maintenance'] / 90, 1.0)
        
        # Create failure labels based on realistic conditions
        failure_conditions = (
            (df['temperature'] > 100) |  # Overheating
            (df['vibration_level'] > 8) |  # High vibration
            (df['power_output'] < 1000) |  # Low power output
            (df['days_since_maintenance'] > 120) |  # Long time since maintenance
            ((df['temperature'] > 90) & (df['vibration_level'] > 5))  # Combined risk
        )
        
        # Add some randomness to make it more realistic
        random_failures = np.random.random(n_samples) < 0.05  # 5% random failures
        y = (failure_conditions | random_failures).astype(int)
        
        # Balance the dataset a bit more
        failure_indices = np.where(y == 1)[0]
        normal_indices = np.where(y == 0)[0]
        
        # Ensure we have at least 20% failures for better training
        if len(failure_indices) < len(normal_indices) * 0.25:
            additional_failures_needed = int(len(normal_indices) * 0.25) - len(failure_indices)
            additional_failure_indices = np.random.choice(
                normal_indices, 
                size=min(additional_failures_needed, len(normal_indices)), 
                replace=False
            )
            y[additional_failure_indices] = 1
        
        logger.info(f"Generated {n_samples} samples with {y.sum()} failures ({y.mean()*100:.1f}%)")
        
        return df, y
    
    async def predict(self, features: pd.DataFrame) -> Dict[str, Any]:
        """Make prediction for given features"""
        if not self.is_loaded():
            raise RuntimeError("Model not loaded")
        
        try:
            # Ensure features match training format
            features_aligned = await self._align_features(features)
            
            # Scale features
            features_scaled = self.scaler.transform(features_aligned)
            
            # Get prediction probability
            failure_prob = self.model.predict_proba(features_scaled)[0][1]
            
            # Get feature importance for this prediction
            feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))
            
            result = {
                'failure_probability': float(failure_prob),
                'confidence': 0.8,  # Could be calculated based on model uncertainty
                'feature_importance': feature_importance
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise
    
    async def _align_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Align input features with training feature format"""
        if not self.feature_names:
            raise RuntimeError("Feature names not available")
        
        # Create a dataframe with all required features, filled with defaults
        aligned_features = pd.DataFrame(columns=self.feature_names)
        
        # Fill with available features
        for col in self.feature_names:
            if col in features.columns:
                aligned_features[col] = features[col]
            else:
                # Fill missing features with reasonable defaults
                default_values = {
                    'temperature': 75.0,
                    'vibration_level': 2.0,
                    'power_output': 2000.0,
                    'wind_speed': 8.0,
                    'rotation_speed': 25.0,
                    'pressure': 1.2,
                    'humidity': 50.0,
                    'days_since_maintenance': 30.0,
                    'temperature_rolling_mean': 75.0,
                    'vibration_rolling_std': 0.5,
                    'power_efficiency': 250.0,
                    'maintenance_risk': 0.3
                }
                aligned_features[col] = default_values.get(col, 0.0)
        
        return aligned_features
    
    async def retrain(self) -> Dict[str, Any]:
        """Retrain the model (placeholder for future implementation)"""
        try:
            logger.info("Retraining model...")
            
            # For now, just recreate the model with new mock data
            await self._create_and_train_model()
            
            return {
                'status': 'success',
                'last_trained': self.last_trained.isoformat() if self.last_trained else None,
                'metrics': self.training_metrics
            }
            
        except Exception as e:
            logger.error(f"Model retraining failed: {e}")
            raise
    
    async def _save_model(self):
        """Save model, scaler, and metadata to disk"""
        try:
            model_file = os.path.join(self.model_path, "turbine_failure_model.joblib")
            scaler_file = os.path.join(self.model_path, "scaler.joblib")
            metadata_file = os.path.join(self.model_path, "model_metadata.joblib")
            
            joblib.dump(self.model, model_file)
            joblib.dump(self.scaler, scaler_file)
            
            metadata = {
                'feature_names': self.feature_names,
                'last_trained': self.last_trained,
                'training_metrics': self.training_metrics,
                'model_version': self.model_version
            }
            joblib.dump(metadata, metadata_file)
            
            logger.info("Model saved successfully")
            
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            raise 