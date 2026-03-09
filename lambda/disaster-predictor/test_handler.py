"""
Comprehensive tests for Disaster Predictor Lambda Handler
Tests healthcare safety standards and disaster response best practices
"""
import json
import pytest
import boto3
from moto import mock_dynamodb, mock_lambda, mock_sagemaker
from unittest.mock import patch, MagicMock
from datetime import datetime

# Import the handler
from handler import (
    lambda_handler, 
    prepare_model_input, 
    invoke_prediction_model, 
    store_prediction,
    trigger_severity_classification
)

class TestDisasterPredictorSafety:
    """Test suite focusing on healthcare safety standards"""
    
    def test_input_validation_prevents_unsafe_operations(self):
        """Ensure missing critical data doesn't trigger false predictions"""
        # Test missing weather data
        event = {
            'location': {'latitude': 19.0760, 'longitude': 72.8777}
        }
        
        response = lambda_handler(event, None)
        
        assert response['statusCode'] == 400
        assert 'Missing required data' in response['body']
    
    def test_location_validation_for_emergency_response(self):
        """Ensure location data is validated for emergency coordination"""
        event = {
            'weather_data': {'temperature': 35, 'humidity': 80},
            'location': {}  # Missing coordinates
        }
        
        response = lambda_handler(event, None)
        assert response['statusCode'] == 400
    
    def test_disaster_threshold_triggers_appropriate_response(self):
        """Test that disaster probability > 0.3 triggers severity classification"""
        with patch('handler.invoke_prediction_model') as mock_predict, \
             patch('handler.store_prediction') as mock_store, \
             patch('handler.trigger_severity_classification') as mock_trigger:
            
            # Mock high-risk prediction
            mock_predict.return_value = {
                'disaster_probability': 0.8,
                'disaster_type': 'flood',
                'confidence': 0.9,
                'risk_factors': ['heavy_rainfall', 'river_overflow']
            }
            
            event = {
                'weather_data': {'temperature': 35, 'humidity': 90, 'rainfall': 150},
                'satellite_data': {'elevation': 10, 'soil_moisture': 0.8},
                'location': {'latitude': 19.0760, 'longitude': 72.8777}
            }
            
            response = lambda_handler(event, None)
            
            # Verify severity classification was triggered for high-risk prediction
            mock_trigger.assert_called_once()
            assert response['statusCode'] == 200
    
    def test_low_risk_prediction_does_not_trigger_false_alarms(self):
        """Ensure low-risk predictions don't trigger unnecessary emergency responses"""
        with patch('handler.invoke_prediction_model') as mock_predict, \
             patch('handler.store_prediction') as mock_store, \
             patch('handler.trigger_severity_classification') as mock_trigger:
            
            # Mock low-risk prediction
            mock_predict.return_value = {
                'disaster_probability': 0.1,
                'disaster_type': 'none',
                'confidence': 0.7,
                'risk_factors': []
            }
            
            event = {
                'weather_data': {'temperature': 25, 'humidity': 60, 'rainfall': 5},
                'satellite_data': {'elevation': 100, 'soil_moisture': 0.3},
                'location': {'latitude': 19.0760, 'longitude': 72.8777}
            }
            
            response = lambda_handler(event, None)
            
            # Verify severity classification was NOT triggered
            mock_trigger.assert_not_called()
            assert response['statusCode'] == 200

class TestModelInputPreparation:
    """Test data preparation for ML model"""
    
    def test_prepare_model_input_handles_missing_data_safely(self):
        """Ensure missing data doesn't crash the system during emergencies"""
        weather_data = {'temperature': 35}  # Missing other fields
        satellite_data = {}  # Empty
        location = {'latitude': 19.0760, 'longitude': 72.8777}
        
        result = prepare_model_input(weather_data, satellite_data, location)
        
        # Should handle missing data gracefully
        assert result['temperature'] == 35
        assert result['humidity'] is None
        assert result['latitude'] == 19.0760
        assert result['elevation'] is None
    
    def test_prepare_model_input_complete_data(self):
        """Test with complete input data"""
        weather_data = {
            'temperature': 35,
            'humidity': 80,
            'rainfall': 100,
            'wind_speed': 25,
            'pressure': 1013
        }
        satellite_data = {
            'elevation': 50,
            'vegetation_index': 0.6,
            'soil_moisture': 0.7
        }
        location = {'latitude': 19.0760, 'longitude': 72.8777}
        
        result = prepare_model_input(weather_data, satellite_data, location)
        
        assert result['temperature'] == 35
        assert result['humidity'] == 80
        assert result['rainfall'] == 100
        assert result['wind_speed'] == 25
        assert result['pressure'] == 1013
        assert result['latitude'] == 19.0760
        assert result['longitude'] == 72.8777
        assert result['elevation'] == 50
        assert result['vegetation_index'] == 0.6
        assert result['soil_moisture'] == 0.7

class TestSageMakerIntegration:
    """Test SageMaker model invocation for healthcare safety"""
    
    def test_sagemaker_failure_returns_safe_defaults(self):
        """Ensure SageMaker failures don't prevent emergency response"""
        with patch('handler.sagemaker_runtime') as mock_sagemaker:
            # Simulate SageMaker endpoint failure
            mock_sagemaker.invoke_endpoint.side_effect = Exception("Endpoint unavailable")
            
            model_input = {'temperature': 35, 'humidity': 80}
            result = invoke_prediction_model(model_input)
            
            # Should return safe defaults that don't trigger false alarms
            assert result['disaster_probability'] == 0
            assert result['disaster_type'] == 'unknown'
            assert result['confidence'] == 0
            assert result['risk_factors'] == []
    
    def test_sagemaker_success_returns_valid_prediction(self):
        """Test successful SageMaker prediction"""
        with patch('handler.sagemaker_runtime') as mock_sagemaker:
            # Mock successful response
            mock_response = {
                'Body': MagicMock()
            }
            mock_response['Body'].read.return_value.decode.return_value = json.dumps({
                'probability': 0.8,
                'type': 'flood',
                'confidence': 0.9,
                'risk_factors': ['heavy_rainfall', 'river_overflow']
            })
            mock_sagemaker.invoke_endpoint.return_value = mock_response
            
            model_input = {'temperature': 35, 'humidity': 90}
            result = invoke_prediction_model(model_input)
            
            assert result['disaster_probability'] == 0.8
            assert result['disaster_type'] == 'flood'
            assert result['confidence'] == 0.9
            assert 'heavy_rainfall' in result['risk_factors']

class TestDataPersistence:
    """Test data storage for audit and analysis"""
    
    @mock_dynamodb
    def test_store_prediction_creates_audit_trail(self):
        """Ensure predictions are stored for healthcare audit requirements"""
        # Create mock DynamoDB table
        dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
        table = dynamodb.create_table(
            TableName='LifeGuardAI-Predictions',
            KeySchema=[
                {'AttributeName': 'prediction_id', 'KeyType': 'HASH'}
            ],
            AttributeDefinitions=[
                {'AttributeName': 'prediction_id', 'AttributeType': 'S'}
            ],
            BillingMode='PAY_PER_REQUEST'
        )
        
        prediction = {
            'disaster_probability': 0.8,
            'disaster_type': 'flood',
            'confidence': 0.9
        }
        location = {'latitude': 19.0760, 'longitude': 72.8777}
        
        with patch('handler.dynamodb', dynamodb):
            store_prediction(prediction, location)
        
        # Verify data was stored
        items = list(table.scan()['Items'])
        assert len(items) == 1
        assert items[0]['prediction']['disaster_probability'] == 0.8
        assert 'ttl' in items[0]  # TTL for data lifecycle management
    
    def test_store_prediction_handles_database_failure(self):
        """Ensure database failures don't crash the prediction system"""
        with patch('handler.dynamodb') as mock_db:
            mock_table = MagicMock()
            mock_table.put_item.side_effect = Exception("Database unavailable")
            mock_db.Table.return_value = mock_table
            
            prediction = {'disaster_probability': 0.8}
            location = {'latitude': 19.0760, 'longitude': 72.8777}
            
            # Should not raise exception
            store_prediction(prediction, location)

class TestSeverityClassificationTrigger:
    """Test triggering of severity classification for healthcare coordination"""
    
    def test_trigger_severity_classification_invokes_lambda(self):
        """Ensure severity classification is triggered for healthcare coordination"""
        with patch('boto3.client') as mock_boto:
            mock_lambda = MagicMock()
            mock_boto.return_value = mock_lambda
            
            prediction = {
                'disaster_probability': 0.8,
                'disaster_type': 'flood',
                'confidence': 0.9
            }
            
            trigger_severity_classification(prediction)
            
            # Verify Lambda was invoked
            mock_lambda.invoke.assert_called_once()
            call_args = mock_lambda.invoke.call_args
            assert call_args[1]['FunctionName'] == 'LifeGuardAI-SeverityClassifier'
            assert call_args[1]['InvocationType'] == 'Event'  # Async invocation
    
    def test_trigger_handles_lambda_failure_gracefully(self):
        """Ensure Lambda invocation failures don't prevent prediction storage"""
        with patch('boto3.client') as mock_boto:
            mock_lambda = MagicMock()
            mock_lambda.invoke.side_effect = Exception("Lambda unavailable")
            mock_boto.return_value = mock_lambda
            
            prediction = {'disaster_probability': 0.8}
            
            # Should not raise exception
            trigger_severity_classification(prediction)

class TestHealthcareComplianceRequirements:
    """Test compliance with healthcare and disaster response standards"""
    
    def test_prediction_includes_required_healthcare_fields(self):
        """Ensure predictions include all fields needed for healthcare coordination"""
        with patch('handler.invoke_prediction_model') as mock_predict:
            mock_predict.return_value = {
                'disaster_probability': 0.8,
                'disaster_type': 'flood',
                'confidence': 0.9,
                'risk_factors': ['heavy_rainfall']
            }
            
            event = {
                'weather_data': {'temperature': 35, 'humidity': 90},
                'satellite_data': {'elevation': 10},
                'location': {'latitude': 19.0760, 'longitude': 72.8777}
            }
            
            with patch('handler.store_prediction'), \
                 patch('handler.trigger_severity_classification'):
                
                response = lambda_handler(event, None)
                response_data = json.loads(response['body'])
                
                # Verify required fields for healthcare coordination
                prediction = response_data['prediction']
                assert 'disaster_probability' in prediction
                assert 'disaster_type' in prediction
                assert 'confidence' in prediction
                assert 'risk_factors' in prediction
                assert 'timestamp' in response_data
    
    def test_error_handling_maintains_system_availability(self):
        """Ensure errors don't prevent system availability during emergencies"""
        # Test with completely invalid input
        event = None
        
        response = lambda_handler(event, None)
        
        # Should return error but not crash
        assert response['statusCode'] == 500
        assert 'error' in response['body']
    
    def test_logging_provides_audit_trail(self):
        """Ensure proper logging for healthcare audit requirements"""
        with patch('handler.logger') as mock_logger, \
             patch('handler.invoke_prediction_model') as mock_predict:
            
            mock_predict.side_effect = Exception("Model error")
            
            event = {
                'weather_data': {'temperature': 35},
                'location': {'latitude': 19.0760, 'longitude': 72.8777}
            }
            
            lambda_handler(event, None)
            
            # Verify error was logged for audit trail
            mock_logger.error.assert_called()

if __name__ == '__main__':
    pytest.main([__file__, '-v'])