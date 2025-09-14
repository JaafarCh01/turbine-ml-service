#!/usr/bin/env python3
"""
Simple test script for the Turbine ML Service
"""

import asyncio
import json
from datetime import datetime, timedelta
import sys
import os

# Add the app directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))

from app.schemas.turbine_schemas import (
    TurbinePredictionRequest,
    TurbineInfo,
    SensorData,
    MaintenanceHistory,
    TurbineStatus
)
from app.services.prediction_service import PredictionService

async def test_prediction_service():
    """Test the prediction service with mock data"""
    
    print("🚀 Testing Turbine ML Service...")
    
    # Initialize the service
    print("📊 Initializing prediction service...")
    service = PredictionService()
    await service.initialize()
    
    # Create test data
    turbine_info = TurbineInfo(
        id="test-turbine-001",
        name="Test Turbine Alpha",
        location="Test Wind Farm",
        status=TurbineStatus.ACTIVE,
        installation_date=datetime.utcnow() - timedelta(days=365*3),  # 3 years old
        last_maintenance=datetime.utcnow() - timedelta(days=30)  # 30 days ago
    )
    
    current_sensor_data = SensorData(
        timestamp=datetime.utcnow(),
        temperature=85.5,
        vibration_level=3.2,
        power_output=1850.0,
        wind_speed=12.5,
        rotation_speed=28.5,
        pressure=1.15,
        humidity=65.0
    )
    
    maintenance_history = MaintenanceHistory(
        maintenance_count_30d=0,
        maintenance_count_90d=1,
        days_since_last_maintenance=30,
        avg_maintenance_interval=45.0
    )
    
    # Create prediction request
    request = TurbinePredictionRequest(
        turbine_info=turbine_info,
        current_sensor_data=current_sensor_data,
        historical_sensor_data=[],  # Empty for this test
        maintenance_history=maintenance_history
    )
    
    # Test single prediction
    print("🔮 Testing single prediction...")
    try:
        prediction = await service.predict_failure(request)
        print(f"✅ Single prediction successful!")
        print(f"   Turbine ID: {prediction.turbine_id}")
        print(f"   Failure Probability: {prediction.failure_probability:.3f}")
        print(f"   Risk Level: {prediction.risk_level}")
        print(f"   Confidence: {prediction.confidence_score:.3f}")
        print(f"   Recommendations: {len(prediction.recommendations)} items")
        
        # Print first recommendation
        if prediction.recommendations:
            print(f"   First recommendation: {prediction.recommendations[0]}")
            
    except Exception as e:
        print(f"❌ Single prediction failed: {e}")
        return False
    
    # Test batch prediction
    print("\n📦 Testing batch prediction...")
    try:
        # Create a second turbine with different data
        turbine_info_2 = TurbineInfo(
            id="test-turbine-002",
            name="Test Turbine Beta",
            location="Test Wind Farm",
            status=TurbineStatus.ACTIVE,
            installation_date=datetime.utcnow() - timedelta(days=365*2),
            last_maintenance=datetime.utcnow() - timedelta(days=60)
        )
        
        # Higher risk sensor data
        current_sensor_data_2 = SensorData(
            timestamp=datetime.utcnow(),
            temperature=95.0,  # Higher temperature
            vibration_level=6.5,  # Higher vibration
            power_output=1200.0,  # Lower power
            wind_speed=10.0,
            rotation_speed=22.0,
            pressure=1.0,
            humidity=75.0
        )
        
        maintenance_history_2 = MaintenanceHistory(
            maintenance_count_30d=1,
            maintenance_count_90d=2,
            days_since_last_maintenance=60,
            avg_maintenance_interval=30.0
        )
        
        request_2 = TurbinePredictionRequest(
            turbine_info=turbine_info_2,
            current_sensor_data=current_sensor_data_2,
            historical_sensor_data=[],
            maintenance_history=maintenance_history_2
        )
        
        # Batch prediction
        batch_predictions = await service.predict_batch_failures([request, request_2])
        
        print(f"✅ Batch prediction successful!")
        print(f"   Processed {len(batch_predictions)} turbines")
        
        for i, pred in enumerate(batch_predictions, 1):
            print(f"   Turbine {i}: {pred.turbine_id} - Risk: {pred.risk_level} ({pred.failure_probability:.3f})")
            
    except Exception as e:
        print(f"❌ Batch prediction failed: {e}")
        return False
    
    # Test model status
    print("\n🏥 Testing model status...")
    try:
        status = await service.get_model_status()
        print(f"✅ Model status: {status}")
    except Exception as e:
        print(f"❌ Model status check failed: {e}")
        return False
    
    print("\n🎉 All tests passed! The service is working correctly.")
    return True

def test_schemas():
    """Test that all schemas can be created properly"""
    print("📋 Testing schemas...")
    
    try:
        # Test creating all schema objects
        turbine_info = TurbineInfo(
            id="schema-test",
            name="Schema Test",
            location="Test Location",
            status=TurbineStatus.ACTIVE
        )
        
        sensor_data = SensorData(
            timestamp=datetime.utcnow(),
            temperature=75.0,
            vibration_level=2.0,
            power_output=2000.0,
            wind_speed=8.0,
            rotation_speed=25.0,
            pressure=1.2,
            humidity=50.0
        )
        
        maintenance = MaintenanceHistory(
            maintenance_count_30d=0,
            maintenance_count_90d=1,
            days_since_last_maintenance=30,
            avg_maintenance_interval=60.0
        )
        
        request = TurbinePredictionRequest(
            turbine_info=turbine_info,
            current_sensor_data=sensor_data,
            maintenance_history=maintenance
        )
        
        print("✅ All schemas created successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Schema test failed: {e}")
        return False

async def main():
    """Main test function"""
    print("🧪 Starting Turbine ML Service Tests\n")
    
    # Test schemas first
    if not test_schemas():
        return
    
    print()
    
    # Test the service
    success = await test_prediction_service()
    
    if success:
        print("\n✅ All tests completed successfully!")
        print("🚀 The Turbine ML Service is ready to use!")
    else:
        print("\n❌ Some tests failed. Please check the error messages above.")

if __name__ == "__main__":
    asyncio.run(main()) 