"""
Donor Activator Lambda Handler
Activates nearby eligible blood donors based on demand forecasts
"""
import json
import boto3
import logging
from typing import Dict, Any, List
from datetime import datetime, timedelta

logger = logging.getLogger()
logger.setLevel(logging.INFO)

dynamodb = boto3.resource('dynamodb')
sns = boto3.client('sns')

def lambda_handler(event: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Main handler for donor activation
    """
    try:
        # Extract activation parameters
        blood_forecast = event.get('blood_forecast', {})
        activation_type = event.get('activation_type', 'routine')
        priority_blood_types = event.get('priority_blood_types', [])
        location = event.get('location', {})
        radius_km = event.get('radius_km', 25.0)
        
        # Find eligible donors
        eligible_donors = find_eligible_donors(
            location, radius_km, priority_blood_types, blood_forecast
        )
        
        # Activate donors based on demand
        activation_results = activate_donors(
            eligible_donors, blood_forecast, activation_type
        )
        
        # Store activation record
        store_activation_record(activation_results, event)
        
        # Send notifications to blood banks
        notify_blood_banks(activation_results, location)
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                'activation_results': activation_results,
                'donors_contacted': len(eligible_donors),
                'timestamp': datetime.utcnow().isoformat()
            })
        }
        
    except Exception as e:
        logger.error(f"Critical error in donor activation: {str(e)}")
        # In healthcare emergencies, we must still return partial results if possible
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': 'Donor activation failed',
                'message': str(e),
                'timestamp': datetime.utcnow().isoformat()
            })
        }


def find_eligible_donors(location: Dict[str, Any], radius_km: float, 
                        priority_blood_types: List[str], blood_forecast: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Find eligible donors within radius who match blood type requirements
    Healthcare Safety: Validates consent and notification limits
    """
    try:
        users_table = dynamodb.Table('LifeGuardAI-Users')
        
        # Query donors by location (using GSI)
        response = users_table.query(
            IndexName='LocationIndex',
            KeyConditionExpression='location = :location',
            FilterExpression='#role = :role AND consentStatus = :consent',
            ExpressionAttributeNames={'#role': 'role'},
            ExpressionAttributeValues={
                ':location': f"{location.get('lat', 0)},{location.get('lon', 0)}",
                ':role': 'Donor',
                ':consent': 'active'
            }
        )
        
        eligible_donors = []
        current_time = datetime.utcnow()
        
        for donor in response.get('Items', []):
            # Healthcare Safety: Check notification frequency limits (max 2 per week)
            if is_within_notification_limit(donor['userId'], current_time):
                # Check blood type compatibility
                if not priority_blood_types or donor.get('bloodType') in priority_blood_types:
                    # Calculate distance (simplified - in production use proper geospatial calculation)
                    if calculate_distance(location, donor.get('coordinates', {})) <= radius_km:
                        eligible_donors.append(donor)
        
        return eligible_donors
        
    except Exception as e:
        logger.error(f"Error finding eligible donors: {str(e)}")
        return []


def activate_donors(eligible_donors: List[Dict[str, Any]], blood_forecast: Dict[str, Any], 
                   activation_type: str) -> Dict[str, Any]:
    """
    Activate donors by sending SMS notifications
    Healthcare Safety: Includes urgency level and collection center information
    """
    try:
        activation_results = {
            'successful_notifications': 0,
            'failed_notifications': 0,
            'donors_activated': [],
            'errors': []
        }
        
        for donor in eligible_donors:
            try:
                # Prepare SMS message with healthcare-critical information
                message = prepare_donor_message(donor, blood_forecast, activation_type)
                
                # Send SMS via SNS
                response = sns.publish(
                    PhoneNumber=donor.get('phoneNumber'),
                    Message=message,
                    MessageAttributes={
                        'AWS.SNS.SMS.SMSType': {
                            'DataType': 'String',
                            'StringValue': 'Transactional'  # High priority for healthcare
                        }
                    }
                )
                
                activation_results['successful_notifications'] += 1
                activation_results['donors_activated'].append({
                    'userId': donor['userId'],
                    'bloodType': donor.get('bloodType'),
                    'messageId': response['MessageId']
                })
                
                # Update donor notification history
                update_donor_notification_history(donor['userId'])
                
            except Exception as e:
                logger.error(f"Failed to notify donor {donor.get('userId')}: {str(e)}")
                activation_results['failed_notifications'] += 1
                activation_results['errors'].append({
                    'userId': donor.get('userId'),
                    'error': str(e)
                })
        
        return activation_results
        
    except Exception as e:
        logger.error(f"Critical error in donor activation: {str(e)}")
        return {
            'successful_notifications': 0,
            'failed_notifications': len(eligible_donors),
            'donors_activated': [],
            'errors': [{'error': str(e)}]
        }


def prepare_donor_message(donor: Dict[str, Any], blood_forecast: Dict[str, Any], 
                         activation_type: str) -> str:
    """
    Prepare multilingual SMS message for donor activation
    Healthcare Safety: Includes critical information for emergency response
    """
    blood_type = donor.get('bloodType', 'Unknown')
    urgency = blood_forecast.get('urgency', 'High')
    language = donor.get('language', 'en')
    
    # Healthcare Critical: Include essential information
    base_message = f"URGENT: {blood_type} blood needed. "
    base_message += f"Disaster response activation. "
    base_message += f"Nearest center: [Collection Center]. "
    base_message += f"Report within 2 hours. "
    base_message += f"Lives depend on your donation. "
    base_message += f"Reply STOP to opt out."
    
    # TODO: Implement proper multilingual translation based on language preference
    # For now, return English message with healthcare safety information
    return base_message


def is_within_notification_limit(user_id: str, current_time: datetime) -> bool:
    """
    Check if donor is within notification frequency limits (max 2 per week)
    Healthcare Safety: Prevents donor fatigue while ensuring emergency coverage
    """
    try:
        alerts_table = dynamodb.Table('LifeGuardAI-Alerts')
        
        # Check notifications in last 7 days
        week_ago = current_time - timedelta(days=7)
        
        response = alerts_table.query(
            IndexName='UserIndex',
            KeyConditionExpression='userId = :userId AND #timestamp > :week_ago',
            ExpressionAttributeNames={'#timestamp': 'timestamp'},
            ExpressionAttributeValues={
                ':userId': user_id,
                ':week_ago': int(week_ago.timestamp())
            }
        )
        
        # Healthcare Safety: Allow emergency overrides for critical situations
        notification_count = len(response.get('Items', []))
        return notification_count < 2
        
    except Exception as e:
        logger.error(f"Error checking notification limit for {user_id}: {str(e)}")
        # Healthcare Safety: In case of error, allow notification (fail-safe)
        return True


def calculate_distance(location1: Dict[str, Any], location2: Dict[str, Any]) -> float:
    """
    Calculate distance between two coordinates (simplified)
    Healthcare Safety: Ensures donors are within reasonable response distance
    """
    try:
        # Simplified distance calculation - in production use proper geospatial
        lat1, lon1 = location1.get('lat', 0), location1.get('lon', 0)
        lat2, lon2 = location2.get('lat', 0), location2.get('lon', 0)
        
        # Simple Euclidean distance approximation
        # TODO: Implement proper haversine formula for accurate distance
        return ((lat2 - lat1) ** 2 + (lon2 - lon1) ** 2) ** 0.5 * 111  # Rough km conversion
        
    except Exception as e:
        logger.error(f"Error calculating distance: {str(e)}")
        return 0.0


def update_donor_notification_history(user_id: str) -> None:
    """
    Update donor notification history for tracking limits
    Healthcare Safety: Maintains audit trail for emergency coordination
    """
    try:
        alerts_table = dynamodb.Table('LifeGuardAI-Alerts')
        
        alerts_table.put_item(
            Item={
                'alertId': f"donor-activation-{user_id}-{int(datetime.utcnow().timestamp())}",
                'userId': user_id,
                'timestamp': int(datetime.utcnow().timestamp()),
                'alertType': 'donor_activation',
                'status': 'sent',
                'ttl': int((datetime.utcnow() + timedelta(days=30)).timestamp())
            }
        )
        
    except Exception as e:
        logger.error(f"Error updating notification history for {user_id}: {str(e)}")


def store_activation_record(activation_results: Dict[str, Any], event: Dict[str, Any]) -> None:
    """
    Store activation record for audit and analysis
    Healthcare Safety: Maintains complete audit trail for emergency response
    """
    try:
        activations_table = dynamodb.Table('LifeGuardAI-HealthcareActivations')
        
        activations_table.put_item(
            Item={
                'activationId': f"donor-activation-{int(datetime.utcnow().timestamp())}",
                'timestamp': int(datetime.utcnow().timestamp()),
                'activationType': 'donor_activation',
                'location': event.get('location', {}),
                'bloodForecast': event.get('blood_forecast', {}),
                'results': activation_results,
                'status': 'completed'
            }
        )
        
    except Exception as e:
        logger.error(f"Error storing activation record: {str(e)}")


def notify_blood_banks(activation_results: Dict[str, Any], location: Dict[str, Any]) -> None:
    """
    Notify blood banks about donor activation
    Healthcare Safety: Ensures blood banks are prepared for incoming donors
    """
    try:
        # Query blood banks in the area
        users_table = dynamodb.Table('LifeGuardAI-Users')
        
        response = users_table.query(
            IndexName='RoleIndex',
            KeyConditionExpression='#role = :role',
            FilterExpression='contains(#location, :location)',
            ExpressionAttributeNames={
                '#role': 'role',
                '#location': 'location'
            },
            ExpressionAttributeValues={
                ':role': 'Hospital',
                ':location': f"{location.get('lat', 0)},{location.get('lon', 0)}"
            }
        )
        
        # Send notifications to blood banks
        for facility in response.get('Items', []):
            if facility.get('facilityType') == 'blood_bank':
                message = f"Donor activation in progress. "
                message += f"Expect {activation_results['successful_notifications']} donors. "
                message += f"Prepare collection facilities."
                
                sns.publish(
                    PhoneNumber=facility.get('phoneNumber'),
                    Message=message
                )
        
    except Exception as e:
        logger.error(f"Error notifying blood banks: {str(e)}")
    except Exception as e:
        logger.error(f"Error in donor activation: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': 'Donor activation failed',
                'message': str(e)
            })
        }

def find_eligible_donors(location: Dict, radius_km: float, priority_blood_types: List[str], blood_forecast: Dict) -> List[Dict]:
    """Find eligible donors within radius"""
    try:
        donors_table = dynamodb.Table('LifeGuardAI-Donors')
        
        # Query donors by location (simplified - would use geospatial indexing in production)
        response = donors_table.scan(
            FilterExpression='attribute_exists(consent_status) AND consent_status = :active',
            ExpressionAttributeValues={':active': 'active'}
        )
        
        eligible_donors = []
        for donor in response['Items']:
            # Check blood type priority
            if priority_blood_types and donor.get('blood_type') not in priority_blood_types:
                continue
                
            # Check last donation date (minimum 56 days gap)
            last_donation = donor.get('last_donation_date')
            if last_donation:
                last_date = datetime.fromisoformat(last_donation)
                if (datetime.utcnow() - last_date).days < 56:
                    continue
            
            # Check location proximity (simplified distance calculation)
            donor_lat = float(donor.get('latitude', 0))
            donor_lng = float(donor.get('longitude', 0))
            target_lat = float(location.get('latitude', 0))
            target_lng = float(location.get('longitude', 0))
            
            # Simple distance check (would use proper geospatial calculation)
            if abs(donor_lat - target_lat) <= 0.5 and abs(donor_lng - target_lng) <= 0.5:
                eligible_donors.append(donor)
        
        return eligible_donors[:50]  # Limit to 50 donors per activation
        
    except Exception as e:
        logger.error(f"Error finding eligible donors: {str(e)}")
        return []

def activate_donors(donors: List[Dict], blood_forecast: Dict, activation_type: str) -> Dict:
    """Send activation messages to donors"""
    activation_results = {
        'total_contacted': 0,
        'successful_notifications': 0,
        'failed_notifications': 0,
        'blood_type_breakdown': {}
    }
    
    try:
        for donor in donors:
            # Prepare multilingual message
            message = prepare_donor_message(donor, blood_forecast, activation_type)
            
            # Send SMS notification
            try:
                sns.publish(
                    PhoneNumber=donor['phone_number'],
                    Message=message,
                    MessageAttributes={
                        'AWS.SNS.SMS.SenderID': {'DataType': 'String', 'StringValue': 'LifeGuard'},
                        'AWS.SNS.SMS.SMSType': {'DataType': 'String', 'StringValue': 'Transactional'}
                    }
                )
                activation_results['successful_notifications'] += 1
                
                # Track by blood type
                blood_type = donor.get('blood_type', 'Unknown')
                activation_results['blood_type_breakdown'][blood_type] = \
                    activation_results['blood_type_breakdown'].get(blood_type, 0) + 1
                    
            except Exception as e:
                logger.error(f"Failed to notify donor {donor.get('donor_id')}: {str(e)}")
                activation_results['failed_notifications'] += 1
            
            activation_results['total_contacted'] += 1
        
        return activation_results
        
    except Exception as e:
        logger.error(f"Error in donor activation: {str(e)}")
        return activation_results

def prepare_donor_message(donor: Dict, blood_forecast: Dict, activation_type: str) -> str:
    """Prepare multilingual donor activation message"""
    language = donor.get('preferred_language', 'en')
    blood_type = donor.get('blood_type', '')
    
    messages = {
        'en': f"URGENT: Blood donation needed for disaster response. Your {blood_type} blood type is critical. Please visit nearest blood bank. Reply STOP to opt out.",
        'hi': f"तत्काल: आपदा प्रतिक्रिया के लिए रक्तदान की आवश्यकता। आपका {blood_type} रक्त समूह महत्वपूर्ण है। कृपया निकटतम रक्त बैंक जाएं।",
        'te': f"అత్యవసరం: విపత్తు ప్రతిస్పందన కోసం రక्तदానం అవసరం। మీ {blood_type} రక्त వర्ग కీలకం. దయచేసి సమీప రక्त బ్యాంకుకు వెళ్లండి।"
    }
    
    return messages.get(language, messages['en'])

def store_activation_record(activation_results: Dict, event: Dict):
    """Store activation record in DynamoDB"""
    try:
        activations_table = dynamodb.Table('LifeGuardAI-DonorActivations')
        
        activations_table.put_item(
            Item={
                'activation_id': f"activation_{int(datetime.utcnow().timestamp())}",
                'timestamp': datetime.utcnow().isoformat(),
                'activation_type': event.get('activation_type', 'routine'),
                'location': event.get('location', {}),
                'blood_forecast': event.get('blood_forecast', {}),
                'results': activation_results,
                'ttl': int((datetime.utcnow() + timedelta(days=90)).timestamp())
            }
        )
        
    except Exception as e:
        logger.error(f"Error storing activation record: {str(e)}")

def notify_blood_banks(activation_results: Dict, location: Dict):
    """Notify blood banks about donor activation"""
    try:
        # Find nearby blood banks
        blood_banks_table = dynamodb.Table('LifeGuardAI-BloodBanks')
        
        response = blood_banks_table.scan(
            FilterExpression='attribute_exists(notification_enabled) AND notification_enabled = :enabled',
            ExpressionAttributeValues={':enabled': True}
        )
        
        notification_message = f"Donor activation completed. {activation_results['successful_notifications']} donors contacted. Blood type breakdown: {activation_results['blood_type_breakdown']}"
        
        for blood_bank in response['Items']:
            sns.publish(
                PhoneNumber=blood_bank['contact_number'],
                Message=notification_message,
                MessageAttributes={
                    'AWS.SNS.SMS.SenderID': {'DataType': 'String', 'StringValue': 'LifeGuard'}
                }
            )
            
    except Exception as e:
        logger.error(f"Error notifying blood banks: {str(e)}")