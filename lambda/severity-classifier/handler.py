"""
Severity Classifier Lambda Handler
Classifies disaster severity levels: Minimal, Low, Moderate, High, Critical
"""
import json
import boto3
import logging
from typing import Dict, Any
from datetime import datetime, timedelta

logger = logging.getLogger()
logger.setLevel(logging.INFO)

sagemaker_runtime = boto3.client('sagemaker-runtime')
dynamodb = boto3.resource('dynamodb')
lambda_client = boto3.client('lambda')

SEVERITY_LEVELS = {
    1: 'Minimal',
    2: 'Low', 
    3: 'Moderate',
    4: 'High',
    5: 'Critical'
}

def lambda_handler(event: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Main handler for severity classification
    """
    try:
        # Extract classification parameters
        prediction_results = event.get('prediction_results', {})
        trigger_source = event.get('trigger_source', 'manual')
        
        # Run severity classification
        severity_results = classify_severity(prediction_results)
        
        # Store classification results
        store_severity_results(severity_results, prediction_results)
        
        # Trigger downstream actions based on severity
        trigger_response_actions(severity_results)
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                'severity_results': severity_results,
                'trigger_source': trigger_source,
                'timestamp': datetime.utcnow().isoformat()
            })
        }
        
    except Exception as e:
        logger.error(f"Error in severity classification: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': 'Severity classification failed',
                'message': str(e)
            })
        }

def classify_severity(prediction_results: Dict) -> Dict:
    """Classify disaster severity using ML model and rule-based logic"""
    try:
        # Extract key metrics
        risk_score = prediction_results.get('risk_score', 0)
        disaster_type = prediction_results.get('disaster_type', 'unknown')
        confidence = prediction_results.get('confidence', 0)
        affected_radius = prediction_results.get('affected_radius_km', 0)
        time_to_impact = prediction_results.get('time_to_impact_hours', 72)
        
        # Prepare features for severity classification
        features = [
            risk_score,
            confidence,
            affected_radius,
            time_to_impact,
            get_disaster_type_encoding(disaster_type)
        ]
        
        # Call SageMaker severity classification endpoint
        try:
            endpoint_name = 'lifeguard-ai-severity-classifier'
            
            response = sagemaker_runtime.invoke_endpoint(
                EndpointName=endpoint_name,
                ContentType='application/json',
                Body=json.dumps({'instances': [features]})
            )
            
            result = json.loads(response['Body'].read().decode())
            ml_severity = int(result.get('predicted_severity', 1))
            ml_confidence = float(result.get('confidence', 0.5))
            
        except Exception as e:
            logger.warning(f"ML severity classification failed, using rule-based: {str(e)}")
            ml_severity, ml_confidence = rule_based_severity_classification(prediction_results)
        
        # Apply business rules and adjustments
        final_severity = apply_severity_adjustments(ml_severity, prediction_results)
        
        severity_results = {
            'severity_level': final_severity,
            'severity_name': SEVERITY_LEVELS.get(final_severity, 'Unknown'),
            'ml_severity': ml_severity,
            'ml_confidence': ml_confidence,
            'risk_score': risk_score,
            'disaster_type': disaster_type,
            'affected_radius_km': affected_radius,
            'time_to_impact_hours': time_to_impact,
            'classification_method': 'ml_with_rules',
            'requires_immediate_action': final_severity >= 4,
            'estimated_casualties': estimate_casualties(final_severity, affected_radius),
            'resource_requirements': calculate_resource_requirements(final_severity, affected_radius)
        }
        
        return severity_results
        
    except Exception as e:
        logger.error(f"Error in severity classification: {str(e)}")
        return {
            'severity_level': 1,
            'severity_name': 'Minimal',
            'classification_method': 'fallback',
            'requires_immediate_action': False
        }

def get_disaster_type_encoding(disaster_type: str) -> float:
    """Encode disaster type for ML model"""
    encodings = {
        'flood': 1.0,
        'cyclone': 2.0,
        'earthquake': 3.0,
        'landslide': 4.0,
        'drought': 5.0,
        'fire': 6.0,
        'unknown': 0.0
    }
    return encodings.get(disaster_type.lower(), 0.0)

def rule_based_severity_classification(prediction_results: Dict) -> tuple:
    """Fallback rule-based severity classification"""
    risk_score = prediction_results.get('risk_score', 0)
    affected_radius = prediction_results.get('affected_radius_km', 0)
    time_to_impact = prediction_results.get('time_to_impact_hours', 72)
    
    # Rule-based classification
    if risk_score >= 0.9 and affected_radius >= 50:
        return 5, 0.8  # Critical
    elif risk_score >= 0.8 and affected_radius >= 25:
        return 4, 0.7  # High
    elif risk_score >= 0.6 and affected_radius >= 10:
        return 3, 0.6  # Moderate
    elif risk_score >= 0.4:
        return 2, 0.5  # Low
    else:
        return 1, 0.4  # Minimal

def apply_severity_adjustments(ml_severity: int, prediction_results: Dict) -> int:
    """Apply business rules to adjust ML severity prediction"""
    adjusted_severity = ml_severity
    
    # Adjust based on time to impact
    time_to_impact = prediction_results.get('time_to_impact_hours', 72)
    if time_to_impact <= 6:  # Very urgent
        adjusted_severity = min(5, adjusted_severity + 1)
    elif time_to_impact <= 12:  # Urgent
        adjusted_severity = min(5, adjusted_severity + 0.5)
    
    # Adjust based on disaster type
    disaster_type = prediction_results.get('disaster_type', '').lower()
    if disaster_type in ['earthquake', 'cyclone'] and ml_severity >= 3:
        adjusted_severity = min(5, adjusted_severity + 1)
    
    # Adjust based on affected radius
    affected_radius = prediction_results.get('affected_radius_km', 0)
    if affected_radius >= 100:  # Very large area
        adjusted_severity = min(5, adjusted_severity + 1)
    
    return int(adjusted_severity)

def estimate_casualties(severity_level: int, affected_radius_km: float) -> Dict:
    """Estimate potential casualties based on severity and area"""
    # Population density estimates (people per sq km)
    population_density = 400  # Average for India
    affected_area = 3.14159 * (affected_radius_km ** 2)
    affected_population = int(affected_area * population_density)
    
    casualty_rates = {
        1: {'injured': 0.001, 'critical': 0.0001},  # Minimal
        2: {'injured': 0.005, 'critical': 0.0005},  # Low
        3: {'injured': 0.02, 'critical': 0.002},    # Moderate
        4: {'injured': 0.05, 'critical': 0.005},    # High
        5: {'injured': 0.1, 'critical': 0.01}       # Critical
    }
    
    rates = casualty_rates.get(severity_level, casualty_rates[1])
    
    return {
        'affected_population': affected_population,
        'estimated_injured': int(affected_population * rates['injured']),
        'estimated_critical': int(affected_population * rates['critical'])
    }

def calculate_resource_requirements(severity_level: int, affected_radius_km: float) -> Dict:
    """Calculate required healthcare resources"""
    casualties = estimate_casualties(severity_level, affected_radius_km)
    
    # Resource calculation based on casualties
    injured = casualties['estimated_injured']
    critical = casualties['estimated_critical']
    
    return {
        'blood_units_needed': {
            'O_negative': max(10, int(critical * 0.3)),
            'A_positive': max(5, int(injured * 0.2)),
            'B_positive': max(5, int(injured * 0.15)),
            'AB_positive': max(3, int(injured * 0.1)),
            'total': max(25, int((injured + critical) * 0.4))
        },
        'medical_teams_needed': max(2, int(severity_level * 2)),
        'ambulances_needed': max(3, int(critical * 0.5 + injured * 0.1)),
        'hospital_beds_needed': max(10, int(injured * 0.6 + critical * 1.2)),
        'emergency_supplies': {
            'medical_kits': max(20, int(severity_level * 10)),
            'oxygen_cylinders': max(5, int(critical * 0.8)),
            'iv_fluids': max(50, int(injured * 0.3))
        }
    }

def store_severity_results(severity_results: Dict, prediction_results: Dict):
    """Store severity classification results"""
    try:
        severity_table = dynamodb.Table('LifeGuardAI-SeverityClassifications')
        
        severity_table.put_item(
            Item={
                'classification_id': f"sev_{int(datetime.utcnow().timestamp())}",
                'timestamp': datetime.utcnow().isoformat(),
                'severity_level': severity_results['severity_level'],
                'severity_name': severity_results['severity_name'],
                'prediction_results': prediction_results,
                'severity_results': severity_results,
                'status': 'active',
                'ttl': int((datetime.utcnow() + timedelta(days=30)).timestamp())
            }
        )
        
    except Exception as e:
        logger.error(f"Error storing severity results: {str(e)}")

def trigger_response_actions(severity_results: Dict):
    """Trigger appropriate response actions based on severity"""
    try:
        severity_level = severity_results['severity_level']
        
        # Trigger blood demand forecasting for moderate+ severity
        if severity_level >= 3:
            lambda_client.invoke(
                FunctionName='LifeGuardAI-BloodDemandForecaster',
                InvocationType='Event',
                Payload=json.dumps({
                    'severity_results': severity_results,
                    'trigger_source': 'severity_classifier'
                })
            )
        
        # Trigger healthcare resource activation for high+ severity
        if severity_level >= 4:
            lambda_client.invoke(
                FunctionName='LifeGuardAI-HealthcareResourceActivator',
                InvocationType='Event',
                Payload=json.dumps({
                    'severity_results': severity_results,
                    'trigger_source': 'severity_classifier'
                })
            )
        
        # Trigger alert service for all severity levels
        lambda_client.invoke(
            FunctionName='LifeGuardAI-AlertService',
            InvocationType='Event',
            Payload=json.dumps({
                'severity_results': severity_results,
                'trigger_source': 'severity_classifier'
            })
        )
        
        logger.info(f"Triggered response actions for severity level {severity_level}")
        
    except Exception as e:
        logger.error(f"Error triggering response actions: {str(e)}")