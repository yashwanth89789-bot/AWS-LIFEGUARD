"""
Disaster Predictor Lambda Handler
ML-based disaster prediction using weather, satellite, and historical data
"""
import json
import boto3
import logging
from typing import Dict, Any, List
from datetime import datetime, timedelta
import numpy as np

logger = logging.getLogger()
logger.setLevel(logging.INFO)

sagemaker_runtime = boto3.client('sagemaker-runtime')
dynamodb = boto3.resource('dynamodb')
s3 = boto3.client('s3')

def lambda_handler(event: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Main handler for disaster prediction
    """
    try:
        # Extract prediction parameters
        location = event.get('location', {})
        prediction_horizon = event.get('prediction_horizon_hours', 72)
        data_sources = event.get('data_sources', ['weather', 'satellite', 'historical'])
        
        # Collect input data
        input_data = collect_prediction_data(location, data_sources)
        
        # Run ML prediction
        prediction_results = run_disaster_prediction(input_data, prediction_horizon)
        
        # Store prediction results
        store_prediction_results(prediction_results, location)
        
        # Trigger severity classification if high risk detected
        if prediction_results.get('risk_score', 0) > 0.7:
            trigger_severity_classification(prediction_results)
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                'prediction_results': prediction_results,
                'location': location,
                'timestamp': datetime.utcnow().isoformat()
            })
        }
        
    except Exception as e:
        logger.error(f"Error in disaster prediction: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': 'Disaster prediction failed',
                'message': str(e)
            })
        }

def collect_prediction_data(location: Dict, data_sources: List[str]) -> Dict:
    """Collect data from various sources for prediction"""
    input_data = {
        'location': location,
        'timestamp': datetime.utcnow().isoformat(),
        'features': {}
    }
    
    try:
        if 'weather' in data_sources:
            input_data['features']['weather'] = get_weather_data(location)
        
        if 'satellite' in data_sources:
            input_data['features']['satellite'] = get_satellite_data(location)
        
        if 'historical' in data_sources:
            input_data['features']['historical'] = get_historical_data(location)
        
        return input_data
        
    except Exception as e:
        logger.error(f"Error collecting prediction data: {str(e)}")
        return input_data

def get_weather_data(location: Dict) -> Dict:
    """Get weather data for location"""
    # In production, this would integrate with weather APIs
    # For now, return mock data structure
    return {
        'temperature': 32.5,
        'humidity': 85.0,
        'pressure': 1008.2,
        'wind_speed': 15.3,
        'precipitation': 45.2,
        'cloud_cover': 0.8,
        'forecast_confidence': 0.92
    }

def get_satellite_data(location: Dict) -> Dict:
    """Get satellite imagery data"""
    # In production, this would process satellite imagery
    return {
        'cloud_density': 0.75,
        'vegetation_index': 0.45,
        'water_bodies_change': 0.12,
        'urban_heat_signature': 0.68,
        'data_quality': 0.88
    }

def get_historical_data(location: Dict) -> Dict:
    """Get historical disaster data for location"""
    try:
        predictions_table = dynamodb.Table('LifeGuardAI-Predictions')
        
        # Get historical predictions for this location (last 30 days)
        thirty_days_ago = (datetime.utcnow() - timedelta(days=30)).isoformat()
        
        response = predictions_table.query(
            IndexName='LocationTimestampIndex',
            KeyConditionExpression='location_key = :loc AND prediction_timestamp > :timestamp',
            ExpressionAttributeValues={
                ':loc': f"{location.get('latitude', 0)}_{location.get('longitude', 0)}",
                ':timestamp': thirty_days_ago
            }
        )
        
        historical_events = []
        for item in response['Items']:
            if item.get('actual_severity'):
                historical_events.append({
                    'predicted_severity': item.get('predicted_severity'),
                    'actual_severity': item.get('actual_severity'),
                    'accuracy_score': item.get('accuracy_score', 0)
                })
        
        return {
            'historical_events_count': len(historical_events),
            'average_accuracy': np.mean([e['accuracy_score'] for e in historical_events]) if historical_events else 0,
            'recent_disaster_frequency': len([e for e in historical_events if e['actual_severity'] > 3])
        }
        
    except Exception as e:
        logger.error(f"Error getting historical data: {str(e)}")
        return {'historical_events_count': 0, 'average_accuracy': 0, 'recent_disaster_frequency': 0}

def run_disaster_prediction(input_data: Dict, prediction_horizon: int) -> Dict:
    """Run ML model for disaster prediction"""
    try:
        # Prepare features for ML model
        features = prepare_ml_features(input_data)
        
        # Call SageMaker endpoint
        endpoint_name = 'lifeguard-ai-disaster-predictor'
        
        response = sagemaker_runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType='application/json',
            Body=json.dumps({
                'instances': [features],
                'prediction_horizon': prediction_horizon
            })
        )
        
        # Parse prediction results
        result = json.loads(response['Body'].read().decode())
        
        prediction_results = {
            'risk_score': float(result.get('risk_score', 0)),
            'disaster_type': result.get('disaster_type', 'unknown'),
            'confidence': float(result.get('confidence', 0)),
            'predicted_severity': int(result.get('severity', 1)),
            'time_to_impact_hours': int(result.get('time_to_impact', prediction_horizon)),
            'affected_radius_km': float(result.get('affected_radius', 10)),
            'prediction_horizon_hours': prediction_horizon,
            'model_version': result.get('model_version', '1.0')
        }
        
        return prediction_results
        
    except Exception as e:
        logger.error(f"Error running ML prediction: {str(e)}")
        # Return fallback prediction
        return {
            'risk_score': 0.1,
            'disaster_type': 'unknown',
            'confidence': 0.5,
            'predicted_severity': 1,
            'time_to_impact_hours': prediction_horizon,
            'affected_radius_km': 5.0,
            'prediction_horizon_hours': prediction_horizon,
            'model_version': 'fallback'
        }

def prepare_ml_features(input_data: Dict) -> List[float]:
    """Prepare features for ML model"""
    features = []
    
    # Weather features
    weather = input_data['features'].get('weather', {})
    features.extend([
        weather.get('temperature', 25.0),
        weather.get('humidity', 60.0),
        weather.get('pressure', 1013.0),
        weather.get('wind_speed', 5.0),
        weather.get('precipitation', 0.0),
        weather.get('cloud_cover', 0.5)
    ])
    
    # Satellite features
    satellite = input_data['features'].get('satellite', {})
    features.extend([
        satellite.get('cloud_density', 0.5),
        satellite.get('vegetation_index', 0.5),
        satellite.get('water_bodies_change', 0.0),
        satellite.get('urban_heat_signature', 0.5)
    ])
    
    # Historical features
    historical = input_data['features'].get('historical', {})
    features.extend([
        historical.get('historical_events_count', 0),
        historical.get('average_accuracy', 0.5),
        historical.get('recent_disaster_frequency', 0)
    ])
    
    # Location features
    location = input_data.get('location', {})
    features.extend([
        float(location.get('latitude', 0)),
        float(location.get('longitude', 0)),
        float(location.get('elevation', 0))
    ])
    
    return features

def store_prediction_results(prediction_results: Dict, location: Dict):
    """Store prediction results in DynamoDB"""
    try:
        predictions_table = dynamodb.Table('LifeGuardAI-Predictions')
        
        predictions_table.put_item(
            Item={
                'prediction_id': f"pred_{int(datetime.utcnow().timestamp())}",
                'prediction_timestamp': datetime.utcnow().isoformat(),
                'location': location,
                'location_key': f"{location.get('latitude', 0)}_{location.get('longitude', 0)}",
                'risk_score': prediction_results['risk_score'],
                'disaster_type': prediction_results['disaster_type'],
                'predicted_severity': prediction_results['predicted_severity'],
                'confidence': prediction_results['confidence'],
                'time_to_impact_hours': prediction_results['time_to_impact_hours'],
                'affected_radius_km': prediction_results['affected_radius_km'],
                'model_version': prediction_results['model_version'],
                'status': 'active',
                'ttl': int((datetime.utcnow() + timedelta(days=30)).timestamp())
            }
        )
        
    except Exception as e:
        logger.error(f"Error storing prediction results: {str(e)}")

def trigger_severity_classification(prediction_results: Dict):
    """Trigger severity classification for high-risk predictions"""
    try:
        lambda_client = boto3.client('lambda')
        
        lambda_client.invoke(
            FunctionName='LifeGuardAI-SeverityClassifier',
            InvocationType='Event',  # Asynchronous
            Payload=json.dumps({
                'prediction_results': prediction_results,
                'trigger_source': 'disaster_predictor'
            })
        )
        
        logger.info(f"Triggered severity classification for high-risk prediction")
        
    except Exception as e:
        logger.error(f"Error triggering severity classification: {str(e)}")