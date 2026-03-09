"""
Data Ingestion Lambda Handler
Collects and processes weather, satellite, and historical disaster data
"""
import json
import boto3
import logging
from typing import Dict, Any, List
from datetime import datetime, timedelta
import requests

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client('s3')
dynamodb = boto3.resource('dynamodb')
lambda_client = boto3.client('lambda')

# Data source configurations
DATA_SOURCES = {
    'weather': {
        'enabled': True,
        'api_endpoint': 'https://api.openweathermap.org/data/2.5',
        'update_frequency_minutes': 60
    },
    'satellite': {
        'enabled': True,
        'api_endpoint': 'https://api.nasa.gov/planetary/earth',
        'update_frequency_minutes': 360
    },
    'historical': {
        'enabled': True,
        'update_frequency_minutes': 1440  # Daily
    }
}

def lambda_handler(event: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Main handler for data ingestion
    """
    try:
        # Extract ingestion parameters
        data_source = event.get('data_source', 'all')
        locations = event.get('locations', [])
        force_update = event.get('force_update', False)
        
        # If no locations specified, get default monitoring locations
        if not locations:
            locations = get_monitoring_locations()
        
        # Ingest data from specified sources
        ingestion_results = ingest_data(data_source, locations, force_update)
        
        # Store ingestion metadata
        store_ingestion_metadata(ingestion_results)
        
        # Trigger prediction pipeline if new data available
        if ingestion_results.get('new_data_available', False):
            trigger_prediction_pipeline(ingestion_results)
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                'ingestion_results': ingestion_results,
                'timestamp': datetime.utcnow().isoformat()
            })
        }
        
    except Exception as e:
        logger.error(f"Error in data ingestion: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': 'Data ingestion failed',
                'message': str(e)
            })
        }

def get_monitoring_locations() -> List[Dict]:
    """Get list of locations to monitor for disasters"""
    try:
        locations_table = dynamodb.Table('LifeGuardAI-MonitoringLocations')
        
        response = locations_table.scan(
            FilterExpression='monitoring_enabled = :enabled',
            ExpressionAttributeValues={':enabled': True}
        )
        
        return response['Items']
        
    except Exception as e:
        logger.error(f"Error getting monitoring locations: {str(e)}")
        # Return default high-risk locations in India
        return [
            {'location_id': 'mumbai', 'latitude': 19.0760, 'longitude': 72.8777, 'name': 'Mumbai'},
            {'location_id': 'chennai', 'latitude': 13.0827, 'longitude': 80.2707, 'name': 'Chennai'},
            {'location_id': 'kolkata', 'latitude': 22.5726, 'longitude': 88.3639, 'name': 'Kolkata'},
            {'location_id': 'bhubaneswar', 'latitude': 20.2961, 'longitude': 85.8245, 'name': 'Bhubaneswar'},
            {'location_id': 'kochi', 'latitude': 9.9312, 'longitude': 76.2673, 'name': 'Kochi'}
        ]

def ingest_data(data_source: str, locations: List[Dict], force_update: bool) -> Dict:
    """Ingest data from specified sources"""
    ingestion_results = {
        'weather_data_collected': 0,
        'satellite_data_collected': 0,
        'historical_data_processed': 0,
        'total_locations_processed': 0,
        'new_data_available': False,
        'data_quality_score': 0.0,
        'ingestion_details': {},
        'errors': []
    }
    
    try:
        sources_to_process = []
        if data_source == 'all':
            sources_to_process = ['weather', 'satellite', 'historical']
        else:
            sources_to_process = [data_source]
        
        for source in sources_to_process:
            if DATA_SOURCES.get(source, {}).get('enabled', False):
                try:
                    if source == 'weather':
                        weather_results = ingest_weather_data(locations, force_update)
                        ingestion_results.update(weather_results)
                    elif source == 'satellite':
                        satellite_results = ingest_satellite_data(locations, force_update)
                        ingestion_results.update(satellite_results)
                    elif source == 'historical':
                        historical_results = ingest_historical_data(locations, force_update)
                        ingestion_results.update(historical_results)
                        
                except Exception as e:
                    error_msg = f"Error ingesting {source} data: {str(e)}"
                    logger.error(error_msg)
                    ingestion_results['errors'].append(error_msg)
        
        ingestion_results['total_locations_processed'] = len(locations)
        ingestion_results['data_quality_score'] = calculate_data_quality_score(ingestion_results)
        
        return ingestion_results
        
    except Exception as e:
        logger.error(f"Error in data ingestion: {str(e)}")
        ingestion_results['errors'].append(str(e))
        return ingestion_results

def ingest_weather_data(locations: List[Dict], force_update: bool) -> Dict:
    """Ingest weather data for specified locations"""
    weather_results = {
        'weather_data_collected': 0,
        'weather_ingestion_details': {}
    }
    
    try:
        for location in locations:
            try:
                # Check if recent data exists (unless force update)
                if not force_update and has_recent_weather_data(location):
                    continue
                
                # Collect weather data (mock implementation - would use real weather API)
                weather_data = collect_weather_data(location)
                
                if weather_data:
                    # Store in S3
                    s3_key = f"weather-data/{location['location_id']}/{datetime.utcnow().strftime('%Y/%m/%d/%H')}.json"
                    
                    s3.put_object(
                        Bucket='lifeguard-ai-raw-data',
                        Key=s3_key,
                        Body=json.dumps(weather_data),
                        ContentType='application/json'
                    )
                    
                    # Store metadata in DynamoDB
                    store_weather_metadata(location, weather_data, s3_key)
                    
                    weather_results['weather_data_collected'] += 1
                    weather_results['weather_ingestion_details'][location['location_id']] = {
                        's3_key': s3_key,
                        'data_timestamp': weather_data['timestamp'],
                        'data_quality': weather_data.get('quality_score', 0.8)
                    }
                    
            except Exception as e:
                logger.error(f"Error ingesting weather data for {location.get('location_id')}: {str(e)}")
        
        if weather_results['weather_data_collected'] > 0:
            weather_results['new_data_available'] = True
        
        return weather_results
        
    except Exception as e:
        logger.error(f"Error in weather data ingestion: {str(e)}")
        return weather_results

def collect_weather_data(location: Dict) -> Dict:
    """Collect weather data for a location (mock implementation)"""
    # In production, this would call actual weather APIs
    # For now, return mock data structure
    return {
        'location_id': location['location_id'],
        'latitude': location['latitude'],
        'longitude': location['longitude'],
        'timestamp': datetime.utcnow().isoformat(),
        'temperature': 32.5,
        'humidity': 85.0,
        'pressure': 1008.2,
        'wind_speed': 15.3,
        'wind_direction': 225,
        'precipitation': 45.2,
        'cloud_cover': 0.8,
        'visibility': 8.5,
        'uv_index': 7,
        'forecast_24h': {
            'temperature_max': 35.2,
            'temperature_min': 28.1,
            'precipitation_probability': 0.75,
            'wind_speed_max': 22.1
        },
        'quality_score': 0.92,
        'data_source': 'weather_api'
    }

def has_recent_weather_data(location: Dict) -> bool:
    """Check if recent weather data exists for location"""
    try:
        weather_table = dynamodb.Table('LifeGuardAI-WeatherData')
        
        one_hour_ago = (datetime.utcnow() - timedelta(hours=1)).isoformat()
        
        response = weather_table.query(
            KeyConditionExpression='location_id = :location_id AND data_timestamp > :timestamp',
            ExpressionAttributeValues={
                ':location_id': location['location_id'],
                ':timestamp': one_hour_ago
            },
            Limit=1
        )
        
        return len(response['Items']) > 0
        
    except Exception as e:
        logger.error(f"Error checking recent weather data: {str(e)}")
        return False

def store_weather_metadata(location: Dict, weather_data: Dict, s3_key: str):
    """Store weather data metadata in DynamoDB"""
    try:
        weather_table = dynamodb.Table('LifeGuardAI-WeatherData')
        
        weather_table.put_item(
            Item={
                'location_id': location['location_id'],
                'data_timestamp': weather_data['timestamp'],
                'latitude': weather_data['latitude'],
                'longitude': weather_data['longitude'],
                's3_key': s3_key,
                'temperature': weather_data['temperature'],
                'humidity': weather_data['humidity'],
                'pressure': weather_data['pressure'],
                'wind_speed': weather_data['wind_speed'],
                'precipitation': weather_data['precipitation'],
                'quality_score': weather_data['quality_score'],
                'ttl': int((datetime.utcnow() + timedelta(days=30)).timestamp())
            }
        )
        
    except Exception as e:
        logger.error(f"Error storing weather metadata: {str(e)}")

def ingest_satellite_data(locations: List[Dict], force_update: bool) -> Dict:
    """Ingest satellite imagery data for specified locations"""
    satellite_results = {
        'satellite_data_collected': 0,
        'satellite_ingestion_details': {}
    }
    
    try:
        for location in locations:
            try:
                # Check if recent data exists (unless force update)
                if not force_update and has_recent_satellite_data(location):
                    continue
                
                # Collect satellite data (mock implementation)
                satellite_data = collect_satellite_data(location)
                
                if satellite_data:
                    # Store in S3
                    s3_key = f"satellite-data/{location['location_id']}/{datetime.utcnow().strftime('%Y/%m/%d')}.json"
                    
                    s3.put_object(
                        Bucket='lifeguard-ai-raw-data',
                        Key=s3_key,
                        Body=json.dumps(satellite_data),
                        ContentType='application/json'
                    )
                    
                    # Store metadata
                    store_satellite_metadata(location, satellite_data, s3_key)
                    
                    satellite_results['satellite_data_collected'] += 1
                    satellite_results['satellite_ingestion_details'][location['location_id']] = {
                        's3_key': s3_key,
                        'data_timestamp': satellite_data['timestamp'],
                        'data_quality': satellite_data.get('quality_score', 0.8)
                    }
                    
            except Exception as e:
                logger.error(f"Error ingesting satellite data for {location.get('location_id')}: {str(e)}")
        
        if satellite_results['satellite_data_collected'] > 0:
            satellite_results['new_data_available'] = True
        
        return satellite_results
        
    except Exception as e:
        logger.error(f"Error in satellite data ingestion: {str(e)}")
        return satellite_results

def collect_satellite_data(location: Dict) -> Dict:
    """Collect satellite data for a location (mock implementation)"""
    return {
        'location_id': location['location_id'],
        'latitude': location['latitude'],
        'longitude': location['longitude'],
        'timestamp': datetime.utcnow().isoformat(),
        'cloud_density': 0.75,
        'vegetation_index': 0.45,
        'water_bodies_change': 0.12,
        'urban_heat_signature': 0.68,
        'land_surface_temperature': 42.3,
        'soil_moisture': 0.35,
        'aerosol_optical_depth': 0.28,
        'quality_score': 0.88,
        'data_source': 'satellite_api'
    }

def has_recent_satellite_data(location: Dict) -> bool:
    """Check if recent satellite data exists for location"""
    try:
        satellite_table = dynamodb.Table('LifeGuardAI-SatelliteData')
        
        six_hours_ago = (datetime.utcnow() - timedelta(hours=6)).isoformat()
        
        response = satellite_table.query(
            KeyConditionExpression='location_id = :location_id AND data_timestamp > :timestamp',
            ExpressionAttributeValues={
                ':location_id': location['location_id'],
                ':timestamp': six_hours_ago
            },
            Limit=1
        )
        
        return len(response['Items']) > 0
        
    except Exception as e:
        logger.error(f"Error checking recent satellite data: {str(e)}")
        return False

def store_satellite_metadata(location: Dict, satellite_data: Dict, s3_key: str):
    """Store satellite data metadata in DynamoDB"""
    try:
        satellite_table = dynamodb.Table('LifeGuardAI-SatelliteData')
        
        satellite_table.put_item(
            Item={
                'location_id': location['location_id'],
                'data_timestamp': satellite_data['timestamp'],
                'latitude': satellite_data['latitude'],
                'longitude': satellite_data['longitude'],
                's3_key': s3_key,
                'cloud_density': satellite_data['cloud_density'],
                'vegetation_index': satellite_data['vegetation_index'],
                'water_bodies_change': satellite_data['water_bodies_change'],
                'quality_score': satellite_data['quality_score'],
                'ttl': int((datetime.utcnow() + timedelta(days=30)).timestamp())
            }
        )
        
    except Exception as e:
        logger.error(f"Error storing satellite metadata: {str(e)}")

def ingest_historical_data(locations: List[Dict], force_update: bool) -> Dict:
    """Process and update historical disaster data"""
    historical_results = {
        'historical_data_processed': 0,
        'historical_ingestion_details': {}
    }
    
    try:
        # Process historical disaster records
        historical_data = collect_historical_disaster_data()
        
        if historical_data:
            # Store processed historical data
            s3_key = f"historical-data/processed/{datetime.utcnow().strftime('%Y/%m/%d')}.json"
            
            s3.put_object(
                Bucket='lifeguard-ai-raw-data',
                Key=s3_key,
                Body=json.dumps(historical_data),
                ContentType='application/json'
            )
            
            # Update historical patterns
            update_historical_patterns(historical_data)
            
            historical_results['historical_data_processed'] = len(historical_data)
            historical_results['historical_ingestion_details'] = {
                's3_key': s3_key,
                'records_processed': len(historical_data),
                'processing_timestamp': datetime.utcnow().isoformat()
            }
            historical_results['new_data_available'] = True
        
        return historical_results
        
    except Exception as e:
        logger.error(f"Error in historical data ingestion: {str(e)}")
        return historical_results

def collect_historical_disaster_data() -> List[Dict]:
    """Collect and process historical disaster data"""
    # Mock historical disaster data for India
    return [
        {
            'disaster_id': 'flood_2023_mumbai',
            'disaster_type': 'flood',
            'location': {'latitude': 19.0760, 'longitude': 72.8777, 'name': 'Mumbai'},
            'date': '2023-07-15',
            'severity': 4,
            'casualties': {'injured': 150, 'critical': 25},
            'duration_hours': 48,
            'affected_area_km2': 250,
            'response_time_hours': 6,
            'blood_units_used': {'O_positive': 45, 'A_positive': 30, 'B_positive': 25, 'total': 120}
        },
        {
            'disaster_id': 'cyclone_2023_chennai',
            'disaster_type': 'cyclone',
            'location': {'latitude': 13.0827, 'longitude': 80.2707, 'name': 'Chennai'},
            'date': '2023-11-20',
            'severity': 5,
            'casualties': {'injured': 300, 'critical': 75},
            'duration_hours': 72,
            'affected_area_km2': 500,
            'response_time_hours': 4,
            'blood_units_used': {'O_positive': 90, 'A_positive': 60, 'B_positive': 50, 'total': 250}
        }
    ]

def update_historical_patterns(historical_data: List[Dict]):
    """Update historical disaster patterns in database"""
    try:
        patterns_table = dynamodb.Table('LifeGuardAI-HistoricalPatterns')
        
        for disaster in historical_data:
            patterns_table.put_item(
                Item={
                    'disaster_id': disaster['disaster_id'],
                    'disaster_type': disaster['disaster_type'],
                    'location': disaster['location'],
                    'date': disaster['date'],
                    'severity': disaster['severity'],
                    'casualties': disaster['casualties'],
                    'duration_hours': disaster['duration_hours'],
                    'affected_area_km2': disaster['affected_area_km2'],
                    'response_time_hours': disaster['response_time_hours'],
                    'blood_units_used': disaster['blood_units_used'],
                    'last_updated': datetime.utcnow().isoformat()
                }
            )
            
    except Exception as e:
        logger.error(f"Error updating historical patterns: {str(e)}")

def calculate_data_quality_score(ingestion_results: Dict) -> float:
    """Calculate overall data quality score"""
    try:
        total_sources = 3  # weather, satellite, historical
        successful_sources = 0
        
        if ingestion_results.get('weather_data_collected', 0) > 0:
            successful_sources += 1
        if ingestion_results.get('satellite_data_collected', 0) > 0:
            successful_sources += 1
        if ingestion_results.get('historical_data_processed', 0) > 0:
            successful_sources += 1
        
        base_score = successful_sources / total_sources
        
        # Adjust for errors
        error_count = len(ingestion_results.get('errors', []))
        error_penalty = min(0.3, error_count * 0.1)
        
        return max(0.0, base_score - error_penalty)
        
    except Exception as e:
        logger.error(f"Error calculating data quality score: {str(e)}")
        return 0.5

def trigger_prediction_pipeline(ingestion_results: Dict):
    """Trigger disaster prediction pipeline with new data"""
    try:
        if ingestion_results.get('data_quality_score', 0) >= 0.6:
            lambda_client.invoke(
                FunctionName='LifeGuardAI-DisasterPredictor',
                InvocationType='Event',
                Payload=json.dumps({
                    'trigger_source': 'data_ingestion',
                    'ingestion_results': ingestion_results,
                    'data_sources': ['weather', 'satellite', 'historical']
                })
            )
            
            logger.info("Triggered disaster prediction pipeline with new data")
        else:
            logger.warning(f"Data quality score {ingestion_results.get('data_quality_score')} too low to trigger predictions")
            
    except Exception as e:
        logger.error(f"Error triggering prediction pipeline: {str(e)}")

def store_ingestion_metadata(ingestion_results: Dict):
    """Store data ingestion metadata"""
    try:
        ingestion_table = dynamodb.Table('LifeGuardAI-DataIngestionLogs')
        
        ingestion_table.put_item(
            Item={
                'ingestion_id': f"ingestion_{int(datetime.utcnow().timestamp())}",
                'timestamp': datetime.utcnow().isoformat(),
                'weather_data_collected': ingestion_results.get('weather_data_collected', 0),
                'satellite_data_collected': ingestion_results.get('satellite_data_collected', 0),
                'historical_data_processed': ingestion_results.get('historical_data_processed', 0),
                'total_locations_processed': ingestion_results.get('total_locations_processed', 0),
                'data_quality_score': ingestion_results.get('data_quality_score', 0),
                'errors': ingestion_results.get('errors', []),
                'new_data_available': ingestion_results.get('new_data_available', False),
                'ttl': int((datetime.utcnow() + timedelta(days=7)).timestamp())
            }
        )
        
    except Exception as e:
        logger.error(f"Error storing ingestion metadata: {str(e)}")