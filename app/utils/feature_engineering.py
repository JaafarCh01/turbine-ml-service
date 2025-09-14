import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any
import logging

from app.schemas.turbine_schemas import TurbinePredictionRequest, SensorData

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Feature engineering for turbine sensor data"""
    
    def __init__(self):
        self.feature_names = [
            'temperature', 'vibration_level', 'power_output', 'wind_speed',
            'rotation_speed', 'pressure', 'humidity', 'days_since_maintenance',
            'temperature_rolling_mean', 'vibration_rolling_std', 'power_efficiency',
            'maintenance_risk'
        ]
    
    async def extract_features(self, request: TurbinePredictionRequest) -> pd.DataFrame:
        """Extract features from turbine prediction request"""
        try:
            # Get current sensor data
            current_data = request.current_sensor_data
            historical_data = request.historical_sensor_data
            maintenance_history = request.maintenance_history
            turbine_info = request.turbine_info
            
            # Create base features from current sensor data
            features = {
                'temperature': current_data.temperature,
                'vibration_level': current_data.vibration_level,
                'power_output': current_data.power_output,
                'wind_speed': current_data.wind_speed,
                'rotation_speed': current_data.rotation_speed,
                'pressure': current_data.pressure,
                'humidity': current_data.humidity,
                'days_since_maintenance': maintenance_history.days_since_last_maintenance
            }
            
            # Add historical features if available
            if historical_data:
                historical_features = await self._extract_historical_features(
                    current_data, historical_data
                )
                features.update(historical_features)
            else:
                # Use current values as defaults for historical features
                features.update({
                    'temperature_rolling_mean': current_data.temperature,
                    'vibration_rolling_std': 0.5,
                    'power_efficiency': current_data.power_output / (current_data.wind_speed + 1),
                    'maintenance_risk': min(maintenance_history.days_since_last_maintenance / 90, 1.0)
                })
            
            # Add maintenance-based features
            maintenance_features = await self._extract_maintenance_features(maintenance_history)
            features.update(maintenance_features)
            
            # Add turbine-specific features
            turbine_features = await self._extract_turbine_features(turbine_info)
            features.update(turbine_features)
            
            # Convert to DataFrame
            feature_df = pd.DataFrame([features])
            
            # Ensure all required features are present
            for feature_name in self.feature_names:
                if feature_name not in feature_df.columns:
                    feature_df[feature_name] = self._get_default_feature_value(feature_name)
            
            # Select only required features in correct order
            feature_df = feature_df[self.feature_names]
            
            logger.debug(f"Extracted features: {feature_df.iloc[0].to_dict()}")
            
            return feature_df
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            raise
    
    async def _extract_historical_features(
        self, 
        current_data: SensorData, 
        historical_data: List[SensorData]
    ) -> Dict[str, float]:
        """Extract features from historical sensor data"""
        try:
            # Convert historical data to DataFrame
            hist_df = pd.DataFrame([
                {
                    'timestamp': data.timestamp,
                    'temperature': data.temperature,
                    'vibration_level': data.vibration_level,
                    'power_output': data.power_output,
                    'wind_speed': data.wind_speed,
                    'rotation_speed': data.rotation_speed,
                    'pressure': data.pressure,
                    'humidity': data.humidity
                }
                for data in historical_data
            ])
            
            # Ensure timestamps are timezone-aware for proper sorting
            hist_df['timestamp'] = pd.to_datetime(hist_df['timestamp'], utc=True)
            
            if hist_df.empty:
                return self._get_default_historical_features(current_data)
            
            # Sort by timestamp
            hist_df = hist_df.sort_values('timestamp')
            
            # Calculate rolling statistics
            features = {}
            
            # Temperature features
            temp_values = hist_df['temperature'].tolist() + [current_data.temperature]
            features['temperature_rolling_mean'] = np.mean(temp_values[-7:])  # Last 7 readings
            features['temperature_trend'] = self._calculate_trend(temp_values[-7:])
            
            # Vibration features
            vib_values = hist_df['vibration_level'].tolist() + [current_data.vibration_level]
            features['vibration_rolling_std'] = np.std(vib_values[-7:])
            features['vibration_trend'] = self._calculate_trend(vib_values[-7:])
            
            # Power efficiency
            power_values = hist_df['power_output'].tolist() + [current_data.power_output]
            wind_values = hist_df['wind_speed'].tolist() + [current_data.wind_speed]
            efficiency_values = [p / (w + 1) for p, w in zip(power_values, wind_values)]
            features['power_efficiency'] = np.mean(efficiency_values[-7:])
            
            # Operational stability (coefficient of variation)
            features['temperature_stability'] = np.std(temp_values[-7:]) / (np.mean(temp_values[-7:]) + 1e-6)
            features['power_stability'] = np.std(power_values[-7:]) / (np.mean(power_values[-7:]) + 1e-6)
            
            return features
            
        except Exception as e:
            logger.warning(f"Failed to extract historical features: {e}")
            return self._get_default_historical_features(current_data)
    
    def _calculate_trend(self, values: List[float]) -> float:
        """Calculate simple linear trend in values"""
        if len(values) < 2:
            return 0.0
        
        x = np.arange(len(values))
        y = np.array(values)
        
        # Simple linear regression
        try:
            slope = np.polyfit(x, y, 1)[0]
            return float(slope)
        except:
            return 0.0
    
    def _get_default_historical_features(self, current_data: SensorData) -> Dict[str, float]:
        """Get default historical features when no historical data available"""
        return {
            'temperature_rolling_mean': current_data.temperature,
            'temperature_trend': 0.0,
            'vibration_rolling_std': 0.5,
            'vibration_trend': 0.0,
            'power_efficiency': current_data.power_output / (current_data.wind_speed + 1),
            'temperature_stability': 0.1,
            'power_stability': 0.1
        }
    
    async def _extract_maintenance_features(self, maintenance_history) -> Dict[str, float]:
        """Extract maintenance-related features"""
        features = {
            'maintenance_risk': min(maintenance_history.days_since_last_maintenance / 90, 1.0),
            'maintenance_frequency_30d': maintenance_history.maintenance_count_30d,
            'maintenance_frequency_90d': maintenance_history.maintenance_count_90d,
            'avg_maintenance_interval': maintenance_history.avg_maintenance_interval
        }
        
        # Maintenance urgency score
        if maintenance_history.days_since_last_maintenance > 90:
            features['maintenance_urgency'] = 1.0
        elif maintenance_history.days_since_last_maintenance > 60:
            features['maintenance_urgency'] = 0.7
        elif maintenance_history.days_since_last_maintenance > 30:
            features['maintenance_urgency'] = 0.4
        else:
            features['maintenance_urgency'] = 0.1
        
        return features
    
    async def _extract_turbine_features(self, turbine_info) -> Dict[str, float]:
        """Extract turbine-specific features"""
        features = {}
        
        # Get current UTC time with timezone info
        current_time = datetime.now(timezone.utc)
        
        # Age of turbine
        if turbine_info.installation_date:
            # Ensure installation_date has timezone info
            install_date = turbine_info.installation_date
            if install_date.tzinfo is None:
                install_date = install_date.replace(tzinfo=timezone.utc)
            
            age_days = (current_time - install_date).days
            features['turbine_age_years'] = age_days / 365.25
        else:
            features['turbine_age_years'] = 5.0  # Default age
        
        # Status encoding
        status_encoding = {
            'ACTIVE': 0.0,
            'MAINTENANCE': 0.5,
            'INACTIVE': 1.0
        }
        features['status_encoded'] = status_encoding.get(turbine_info.status, 0.0)
        
        # Time since last maintenance
        if turbine_info.last_maintenance:
            # Ensure last_maintenance has timezone info
            last_maint = turbine_info.last_maintenance
            if last_maint.tzinfo is None:
                last_maint = last_maint.replace(tzinfo=timezone.utc)
            
            days_since = (current_time - last_maint).days
            features['days_since_last_maintenance_alt'] = days_since
        else:
            features['days_since_last_maintenance_alt'] = 60.0  # Default
        
        return features
    
    def _get_default_feature_value(self, feature_name: str) -> float:
        """Get default value for missing features"""
        defaults = {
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
            'maintenance_risk': 0.3,
            'temperature_trend': 0.0,
            'vibration_trend': 0.0,
            'temperature_stability': 0.1,
            'power_stability': 0.1,
            'maintenance_frequency_30d': 0.0,
            'maintenance_frequency_90d': 1.0,
            'avg_maintenance_interval': 60.0,
            'maintenance_urgency': 0.3,
            'turbine_age_years': 5.0,
            'status_encoded': 0.0,
            'days_since_last_maintenance_alt': 30.0
        }
        
        return defaults.get(feature_name, 0.0) 