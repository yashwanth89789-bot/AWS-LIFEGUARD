"""
Blood Demand Forecaster Lambda Handler
Predicts blood demand based on disaster severity and historical patterns
"""
import json
import boto3
import logging
from typing import Dict, Any, List
from datetime import datetime, timedelta

logger = logging.getLogger()
logger.setLevel(logging.INFO)

sagemaker_runtime = boto3.client('sagemaker-runtime')
dynamodb = boto3.resource('dynamodb')
lambda_client = boto3.client('lambda')

BLOOD_TYPES = ['O_negative', 'O_positive', 'A_negative', 'A_positive', 
               'B_negative', 'B_positive', 'AB_negative', 'AB_positive']

def lambda_handler(event: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Main handler for blood demand forecasting
    """
    try:
        # Extract forecasting parameters
        severity_results = event.get('severity_results', {})
        trigger_source = event.get('trigger_source', 'manual')
        forecast_horizon_hours = event.get('forecast_horizon_hours', 72)
        
        # Generate blood demand forecast
        demand_forecast = generate_blood_demand_forecast(severity_results, forecast_horizon_hours)
        
        # Store forecast results
        store_forecast_results(demand_forecast, severity_results)
        
        # Trigger donor activation if high demand predicted
        if should_trigger_donor_activation(demand_forecast):
            trigger_donor_activation(demand_forecast, severity_results)
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                'demand_forecast': demand_forecast,
                'trigger_source': trigger_source,
                'timestamp': datetime.utcnow().isoformat()
            })
        }
        
    except Exception as e:
        logger.error(f"Error in blood demand forecasting: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': 'Blood demand forecasting failed',
                'message': str(e)
            })
        }

def generate_blood_demand_forecast(severity_results: Dict, forecast_horizon_hours: int) -> Dict:
    """Generate blood demand forecast using ML and historical data"""
    try:
        # Extract severity information
        severity_level = severity_results.get('severity_level', 1)
        affected_radius = severity_results.get('affected_radius_km', 10)
        casualties = severity_results.get('estimated_casualties', {})
        
        # Get historical blood usage patterns
        historical_usage = get_historical_blood_usage(severity_level)
        
        # Prepare features for ML forecasting
        features = prepare_forecasting_features(severity_results, historical_usage, forecast_horizon_hours)
        
        # Run ML forecasting model
        ml_forecast = run_ml_forecasting(features)
        
        # Apply business rules and adjustments
        final_forecast = apply_forecasting_adjustments(ml_forecast, severity_results, historical_usage)
        
        # Calculate demand by blood type
        blood_type_demand = calculate_blood_type_demand(final_forecast, casualties)
        
        demand_forecast = {
            'forecast_id': f"forecast_{int(datetime.utcnow().timestamp())}",
            'timestamp': datetime.utcnow().isoformat(),
            'forecast_horizon_hours': forecast_horizon_hours,
            'severity_level': severity_level,
            'total_units_needed': final_forecast.get('total_units', 0),
            'blood_type_breakdown': blood_type_demand,
            'urgency_level': calculate_urgency_level(severity_level, final_forecast),
            'confidence_score': final_forecast.get('confidence', 0.5),
            'peak_demand_hour': final_forecast.get('peak_demand_hour', 24),
            'supply_gap_analysis': analyze_supply_gap(blood_type_demand),
            'recommendations': generate_recommendations(blood_type_demand, severity_level)
        }
        
        return demand_forecast
        
    except Exception as e:
        logger.error(f"Error generating blood demand forecast: {str(e)}")
        return {
            'forecast_id': f"fallback_{int(datetime.utcnow().timestamp())}",
            'total_units_needed': max(50, severity_level * 20),
            'urgency_level': 'high' if severity_level >= 4 else 'medium',
            'confidence_score': 0.3
        }

def get_historical_blood_usage(severity_level: int) -> Dict:
    """Get historical blood usage patterns for similar disasters"""
    try:
        usage_table = dynamodb.Table('LifeGuardAI-BloodUsageHistory')
        
        # Query historical usage for similar severity levels
        response = usage_table.query(
            IndexName='SeverityLevelIndex',
            KeyConditionExpression='severity_level = :severity',
            ExpressionAttributeValues={':severity': severity_level},
            Limit=20
        )
        
        if not response['Items']:
            # Fallback to default patterns
            return get_default_usage_patterns(severity_level)
        
        # Calculate averages from historical data
        total_usage = sum(item.get('total_units_used', 0) for item in response['Items'])
        avg_usage = total_usage / len(response['Items'])
        
        # Calculate blood type distribution
        blood_type_totals = {}
        for blood_type in BLOOD_TYPES:
            blood_type_totals[blood_type] = sum(
                item.get('blood_type_usage', {}).get(blood_type, 0) 
                for item in response['Items']
            ) / len(response['Items'])
        
        return {
            'average_total_usage': avg_usage,
            'blood_type_distribution': blood_type_totals,
            'historical_events_count': len(response['Items']),
            'peak_usage_hour': 24  # Default to 24 hours after disaster
        }
        
    except Exception as e:
        logger.error(f"Error getting historical blood usage: {str(e)}")
        return get_default_usage_patterns(severity_level)

def get_default_usage_patterns(severity_level: int) -> Dict:
    """Default blood usage patterns when no historical data available"""
    base_usage = {
        1: 25,   # Minimal
        2: 50,   # Low
        3: 100,  # Moderate
        4: 250,  # High
        5: 500   # Critical
    }
    
    # Standard blood type distribution in India
    blood_type_distribution = {
        'O_positive': 0.35,
        'A_positive': 0.22,
        'B_positive': 0.25,
        'AB_positive': 0.08,
        'O_negative': 0.04,
        'A_negative': 0.03,
        'B_negative': 0.02,
        'AB_negative': 0.01
    }
    
    total_usage = base_usage.get(severity_level, 50)
    
    return {
        'average_total_usage': total_usage,
        'blood_type_distribution': {
            bt: total_usage * dist for bt, dist in blood_type_distribution.items()
        },
        'historical_events_count': 0,
        'peak_usage_hour': 24
    }

def prepare_forecasting_features(severity_results: Dict, historical_usage: Dict, forecast_horizon: int) -> List[float]:
    """Prepare features for ML forecasting model"""
    features = [
        float(severity_results.get('severity_level', 1)),
        float(severity_results.get('affected_radius_km', 10)),
        float(severity_results.get('estimated_casualties', {}).get('estimated_injured', 0)),
        float(severity_results.get('estimated_casualties', {}).get('estimated_critical', 0)),
        float(historical_usage.get('average_total_usage', 50)),
        float(historical_usage.get('historical_events_count', 0)),
        float(forecast_horizon),
        float(datetime.utcnow().hour),  # Time of day factor
        float(datetime.utcnow().weekday())  # Day of week factor
    ]
    
    return features

def run_ml_forecasting(features: List[float]) -> Dict:
    """Run ML model for blood demand forecasting"""
    try:
        endpoint_name = 'lifeguard-ai-blood-demand-forecaster'
        
        response = sagemaker_runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType='application/json',
            Body=json.dumps({'instances': [features]})
        )
        
        result = json.loads(response['Body'].read().decode())
        
        return {
            'total_units': int(result.get('predicted_demand', 50)),
            'confidence': float(result.get('confidence', 0.5)),
            'peak_demand_hour': int(result.get('peak_hour', 24)),
            'demand_curve': result.get('hourly_demand', [])
        }
        
    except Exception as e:
        logger.warning(f"ML forecasting failed, using fallback: {str(e)}")
        # Fallback calculation
        severity_level = features[0] if features else 1
        return {
            'total_units': int(max(25, severity_level * 50)),
            'confidence': 0.4,
            'peak_demand_hour': 24,
            'demand_curve': []
        }

def apply_forecasting_adjustments(ml_forecast: Dict, severity_results: Dict, historical_usage: Dict) -> Dict:
    """Apply business rules to adjust ML forecast"""
    adjusted_forecast = ml_forecast.copy()
    
    # Adjust based on disaster type
    disaster_type = severity_results.get('disaster_type', '').lower()
    if disaster_type in ['earthquake', 'building_collapse']:
        # Higher blood demand for trauma cases
        adjusted_forecast['total_units'] = int(adjusted_forecast['total_units'] * 1.3)
    elif disaster_type in ['flood', 'cyclone']:
        # Moderate increase for mixed injuries
        adjusted_forecast['total_units'] = int(adjusted_forecast['total_units'] * 1.1)
    
    # Adjust based on time to impact
    time_to_impact = severity_results.get('time_to_impact_hours', 72)
    if time_to_impact <= 12:
        # Urgent preparation needed
        adjusted_forecast['total_units'] = int(adjusted_forecast['total_units'] * 1.2)
    
    # Minimum safety buffer
    adjusted_forecast['total_units'] = max(adjusted_forecast['total_units'], 25)
    
    return adjusted_forecast

def calculate_blood_type_demand(forecast: Dict, casualties: Dict) -> Dict:
    """Calculate demand breakdown by blood type"""
    total_demand = forecast.get('total_units', 50)
    
    # Emergency blood type priorities (O-negative is universal donor)
    emergency_distribution = {
        'O_negative': 0.25,  # Higher for emergency use
        'O_positive': 0.30,
        'A_positive': 0.20,
        'B_positive': 0.15,
        'AB_positive': 0.05,
        'A_negative': 0.02,
        'B_negative': 0.02,
        'AB_negative': 0.01
    }
    
    blood_type_demand = {}
    for blood_type, percentage in emergency_distribution.items():
        blood_type_demand[blood_type] = max(1, int(total_demand * percentage))
    
    return blood_type_demand

def calculate_urgency_level(severity_level: int, forecast: Dict) -> str:
    """Calculate urgency level for blood demand"""
    total_units = forecast.get('total_units', 0)
    
    if severity_level >= 5 or total_units >= 400:
        return 'critical'
    elif severity_level >= 4 or total_units >= 200:
        return 'high'
    elif severity_level >= 3 or total_units >= 100:
        return 'medium'
    else:
        return 'low'

def analyze_supply_gap(blood_type_demand: Dict) -> Dict:
    """Analyze potential supply gaps"""
    try:
        # Get current blood bank inventory
        inventory_table = dynamodb.Table('LifeGuardAI-BloodInventory')
        
        response = inventory_table.scan()
        current_inventory = {}
        
        for item in response['Items']:
            blood_type = item.get('blood_type')
            available_units = item.get('available_units', 0)
            current_inventory[blood_type] = current_inventory.get(blood_type, 0) + available_units
        
        # Calculate gaps
        supply_gaps = {}
        for blood_type, demand in blood_type_demand.items():
            available = current_inventory.get(blood_type, 0)
            gap = max(0, demand - available)
            supply_gaps[blood_type] = {
                'demand': demand,
                'available': available,
                'gap': gap,
                'gap_percentage': (gap / demand * 100) if demand > 0 else 0
            }
        
        return supply_gaps
        
    except Exception as e:
        logger.error(f"Error analyzing supply gap: {str(e)}")
        return {}

def generate_recommendations(blood_type_demand: Dict, severity_level: int) -> List[str]:
    """Generate actionable recommendations"""
    recommendations = []
    
    # High-priority blood types
    high_demand_types = [bt for bt, demand in blood_type_demand.items() if demand >= 50]
    if high_demand_types:
        recommendations.append(f"Prioritize collection of: {', '.join(high_demand_types)}")
    
    # Urgency-based recommendations
    if severity_level >= 4:
        recommendations.append("Activate emergency donor protocols immediately")
        recommendations.append("Contact nearby blood banks for emergency transfers")
    elif severity_level >= 3:
        recommendations.append("Begin proactive donor outreach")
        recommendations.append("Prepare mobile blood collection units")
    
    # O-negative specific (universal donor)
    o_neg_demand = blood_type_demand.get('O_negative', 0)
    if o_neg_demand >= 20:
        recommendations.append("Critical need for O-negative donors (universal donor)")
    
    return recommendations

def should_trigger_donor_activation(demand_forecast: Dict) -> bool:
    """Determine if donor activation should be triggered"""
    total_demand = demand_forecast.get('total_units_needed', 0)
    urgency_level = demand_forecast.get('urgency_level', 'low')
    
    return total_demand >= 100 or urgency_level in ['high', 'critical']

def trigger_donor_activation(demand_forecast: Dict, severity_results: Dict):
    """Trigger donor activation based on forecast"""
    try:
        # Determine priority blood types
        blood_type_demand = demand_forecast.get('blood_type_breakdown', {})
        priority_types = [
            bt for bt, demand in blood_type_demand.items() 
            if demand >= 30  # High demand threshold
        ]
        
        activation_payload = {
            'blood_forecast': demand_forecast,
            'severity_results': severity_results,
            'activation_type': 'emergency' if demand_forecast.get('urgency_level') == 'critical' else 'urgent',
            'priority_blood_types': priority_types,
            'location': severity_results.get('location', {}),
            'radius_km': min(50, severity_results.get('affected_radius_km', 25) * 2)
        }
        
        lambda_client.invoke(
            FunctionName='LifeGuardAI-DonorActivator',
            InvocationType='Event',
            Payload=json.dumps(activation_payload)
        )
        
        logger.info(f"Triggered donor activation for {len(priority_types)} priority blood types")
        
    except Exception as e:
        logger.error(f"Error triggering donor activation: {str(e)}")

def store_forecast_results(demand_forecast: Dict, severity_results: Dict):
    """Store forecast results in DynamoDB"""
    try:
        forecasts_table = dynamodb.Table('LifeGuardAI-BloodForecasts')
        
        forecasts_table.put_item(
            Item={
                'forecast_id': demand_forecast['forecast_id'],
                'timestamp': demand_forecast['timestamp'],
                'severity_level': severity_results.get('severity_level', 1),
                'total_units_needed': demand_forecast['total_units_needed'],
                'blood_type_breakdown': demand_forecast['blood_type_breakdown'],
                'urgency_level': demand_forecast['urgency_level'],
                'confidence_score': demand_forecast['confidence_score'],
                'severity_results': severity_results,
                'status': 'active',
                'ttl': int((datetime.utcnow() + timedelta(days=30)).timestamp())
            }
        )
        
    except Exception as e:
        logger.error(f"Error storing forecast results: {str(e)}")