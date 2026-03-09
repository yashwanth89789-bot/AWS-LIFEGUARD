"""
Healthcare Resource Activator Lambda Handler
Automatically prepares hospitals, ICUs, ambulances, and blood banks based on predictions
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
lambda_client = boto3.client('lambda')

def lambda_handler(event: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Main handler for healthcare resource activation
    """
    try:
        # Extract activation parameters
        severity_results = event.get('severity_results', {})
        trigger_source = event.get('trigger_source', 'manual')
        activation_type = event.get('activation_type', 'standard')
        
        # Activate healthcare resources
        activation_results = activate_healthcare_resources(severity_results, activation_type)
        
        # Store activation records
        store_activation_records(activation_results, severity_results)
        
        # Send notifications to healthcare facilities
        notify_healthcare_facilities(activation_results, severity_results)
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                'activation_results': activation_results,
                'trigger_source': trigger_source,
                'timestamp': datetime.utcnow().isoformat()
            })
        }
        
    except Exception as e:
        logger.error(f"Error in healthcare resource activation: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': 'Healthcare resource activation failed',
                'message': str(e)
            })
        }

def activate_healthcare_resources(severity_results: Dict, activation_type: str) -> Dict:
    """Activate healthcare resources based on severity and requirements"""
    try:
        severity_level = severity_results.get('severity_level', 1)
        resource_requirements = severity_results.get('resource_requirements', {})
        affected_radius = severity_results.get('affected_radius_km', 10)
        
        activation_results = {
            'hospitals_activated': 0,
            'blood_banks_activated': 0,
            'ambulances_dispatched': 0,
            'medical_teams_alerted': 0,
            'icu_beds_reserved': 0,
            'emergency_supplies_prepared': 0,
            'activation_details': {},
            'failed_activations': []
        }
        
        # Activate hospitals
        hospital_results = activate_hospitals(severity_level, resource_requirements, affected_radius)
        activation_results.update(hospital_results)
        
        # Activate blood banks
        blood_bank_results = activate_blood_banks(severity_level, resource_requirements, affected_radius)
        activation_results.update(blood_bank_results)
        
        # Dispatch ambulances
        ambulance_results = dispatch_ambulances(severity_level, resource_requirements, affected_radius)
        activation_results.update(ambulance_results)
        
        # Alert medical teams
        medical_team_results = alert_medical_teams(severity_level, resource_requirements)
        activation_results.update(medical_team_results)
        
        # Prepare emergency supplies
        supply_results = prepare_emergency_supplies(severity_level, resource_requirements)
        activation_results.update(supply_results)
        
        return activation_results
        
    except Exception as e:
        logger.error(f"Error activating healthcare resources: {str(e)}")
        return {
            'hospitals_activated': 0,
            'blood_banks_activated': 0,
            'ambulances_dispatched': 0,
            'activation_status': 'failed',
            'error': str(e)
        }

def activate_hospitals(severity_level: int, resource_requirements: Dict, affected_radius: float) -> Dict:
    """Activate hospitals in the affected area"""
    try:
        hospitals_table = dynamodb.Table('LifeGuardAI-Hospitals')
        
        # Query hospitals in affected area
        response = hospitals_table.scan(
            FilterExpression='attribute_exists(emergency_contact) AND emergency_enabled = :enabled',
            ExpressionAttributeValues={':enabled': True}
        )
        
        hospitals_activated = 0
        icu_beds_reserved = 0
        activation_details = {}
        
        beds_needed = resource_requirements.get('hospital_beds_needed', 10)
        
        for hospital in response['Items']:
            try:
                # Check hospital capacity and location
                available_beds = hospital.get('available_beds', 0)
                icu_capacity = hospital.get('icu_capacity', 0)
                
                if available_beds > 0:
                    # Reserve beds based on severity
                    beds_to_reserve = min(available_beds, max(5, int(beds_needed * 0.3)))
                    icu_to_reserve = min(icu_capacity, max(2, int(severity_level * 2)))
                    
                    # Update hospital status
                    hospitals_table.update_item(
                        Key={'hospital_id': hospital['hospital_id']},
                        UpdateExpression='SET emergency_status = :status, beds_reserved = :beds, icu_reserved = :icu, last_activation = :timestamp',
                        ExpressionAttributeValues={
                            ':status': 'activated',
                            ':beds': beds_to_reserve,
                            ':icu': icu_to_reserve,
                            ':timestamp': datetime.utcnow().isoformat()
                        }
                    )
                    
                    hospitals_activated += 1
                    icu_beds_reserved += icu_to_reserve
                    
                    activation_details[hospital['hospital_id']] = {
                        'hospital_name': hospital.get('hospital_name', 'Unknown'),
                        'beds_reserved': beds_to_reserve,
                        'icu_reserved': icu_to_reserve,
                        'contact': hospital.get('emergency_contact'),
                        'activation_time': datetime.utcnow().isoformat()
                    }
                    
            except Exception as e:
                logger.error(f"Failed to activate hospital {hospital.get('hospital_id')}: {str(e)}")
        
        return {
            'hospitals_activated': hospitals_activated,
            'icu_beds_reserved': icu_beds_reserved,
            'hospital_activation_details': activation_details
        }
        
    except Exception as e:
        logger.error(f"Error activating hospitals: {str(e)}")
        return {'hospitals_activated': 0, 'icu_beds_reserved': 0}

def activate_blood_banks(severity_level: int, resource_requirements: Dict, affected_radius: float) -> Dict:
    """Activate blood banks and prepare blood supplies"""
    try:
        blood_banks_table = dynamodb.Table('LifeGuardAI-BloodBanks')
        
        response = blood_banks_table.scan(
            FilterExpression='attribute_exists(emergency_contact) AND emergency_enabled = :enabled',
            ExpressionAttributeValues={':enabled': True}
        )
        
        blood_banks_activated = 0
        activation_details = {}
        blood_units_prepared = resource_requirements.get('blood_units_needed', {})
        
        for blood_bank in response['Items']:
            try:
                # Check blood bank inventory
                inventory = blood_bank.get('current_inventory', {})
                
                # Prepare blood units based on requirements
                units_prepared = {}
                for blood_type, needed in blood_units_prepared.items():
                    if blood_type != 'total':
                        available = inventory.get(blood_type, 0)
                        to_prepare = min(available, needed)
                        if to_prepare > 0:
                            units_prepared[blood_type] = to_prepare
                
                if units_prepared:
                    # Update blood bank status
                    blood_banks_table.update_item(
                        Key={'blood_bank_id': blood_bank['blood_bank_id']},
                        UpdateExpression='SET emergency_status = :status, units_prepared = :units, last_activation = :timestamp',
                        ExpressionAttributeValues={
                            ':status': 'activated',
                            ':units': units_prepared,
                            ':timestamp': datetime.utcnow().isoformat()
                        }
                    )
                    
                    blood_banks_activated += 1
                    activation_details[blood_bank['blood_bank_id']] = {
                        'blood_bank_name': blood_bank.get('blood_bank_name', 'Unknown'),
                        'units_prepared': units_prepared,
                        'contact': blood_bank.get('emergency_contact'),
                        'activation_time': datetime.utcnow().isoformat()
                    }
                    
            except Exception as e:
                logger.error(f"Failed to activate blood bank {blood_bank.get('blood_bank_id')}: {str(e)}")
        
        return {
            'blood_banks_activated': blood_banks_activated,
            'blood_bank_activation_details': activation_details
        }
        
    except Exception as e:
        logger.error(f"Error activating blood banks: {str(e)}")
        return {'blood_banks_activated': 0}

def dispatch_ambulances(severity_level: int, resource_requirements: Dict, affected_radius: float) -> Dict:
    """Dispatch ambulances for emergency response"""
    try:
        ambulances_table = dynamodb.Table('LifeGuardAI-Ambulances')
        
        response = ambulances_table.scan(
            FilterExpression='ambulance_status = :status',
            ExpressionAttributeValues={':status': 'available'}
        )
        
        ambulances_needed = resource_requirements.get('ambulances_needed', 3)
        ambulances_dispatched = 0
        dispatch_details = {}
        
        for ambulance in response['Items'][:ambulances_needed]:
            try:
                # Dispatch ambulance
                ambulances_table.update_item(
                    Key={'ambulance_id': ambulance['ambulance_id']},
                    UpdateExpression='SET ambulance_status = :status, dispatch_time = :timestamp, assigned_severity = :severity',
                    ExpressionAttributeValues={
                        ':status': 'dispatched',
                        ':timestamp': datetime.utcnow().isoformat(),
                        ':severity': severity_level
                    }
                )
                
                ambulances_dispatched += 1
                dispatch_details[ambulance['ambulance_id']] = {
                    'ambulance_number': ambulance.get('ambulance_number', 'Unknown'),
                    'driver_contact': ambulance.get('driver_contact'),
                    'dispatch_time': datetime.utcnow().isoformat(),
                    'estimated_arrival': (datetime.utcnow() + timedelta(minutes=30)).isoformat()
                }
                
            except Exception as e:
                logger.error(f"Failed to dispatch ambulance {ambulance.get('ambulance_id')}: {str(e)}")
        
        return {
            'ambulances_dispatched': ambulances_dispatched,
            'ambulance_dispatch_details': dispatch_details
        }
        
    except Exception as e:
        logger.error(f"Error dispatching ambulances: {str(e)}")
        return {'ambulances_dispatched': 0}

def alert_medical_teams(severity_level: int, resource_requirements: Dict) -> Dict:
    """Alert medical teams for emergency response"""
    try:
        medical_teams_table = dynamodb.Table('LifeGuardAI-MedicalTeams')
        
        response = medical_teams_table.scan(
            FilterExpression='team_status = :status AND emergency_enabled = :enabled',
            ExpressionAttributeValues={
                ':status': 'available',
                ':enabled': True
            }
        )
        
        teams_needed = resource_requirements.get('medical_teams_needed', 2)
        teams_alerted = 0
        alert_details = {}
        
        for team in response['Items'][:teams_needed]:
            try:
                # Alert medical team
                medical_teams_table.update_item(
                    Key={'team_id': team['team_id']},
                    UpdateExpression='SET team_status = :status, alert_time = :timestamp, assigned_severity = :severity',
                    ExpressionAttributeValues={
                        ':status': 'alerted',
                        ':timestamp': datetime.utcnow().isoformat(),
                        ':severity': severity_level
                    }
                )
                
                teams_alerted += 1
                alert_details[team['team_id']] = {
                    'team_name': team.get('team_name', 'Unknown'),
                    'team_lead_contact': team.get('team_lead_contact'),
                    'specialization': team.get('specialization', 'General'),
                    'alert_time': datetime.utcnow().isoformat()
                }
                
            except Exception as e:
                logger.error(f"Failed to alert medical team {team.get('team_id')}: {str(e)}")
        
        return {
            'medical_teams_alerted': teams_alerted,
            'medical_team_alert_details': alert_details
        }
        
    except Exception as e:
        logger.error(f"Error alerting medical teams: {str(e)}")
        return {'medical_teams_alerted': 0}

def prepare_emergency_supplies(severity_level: int, resource_requirements: Dict) -> Dict:
    """Prepare emergency medical supplies"""
    try:
        supplies_table = dynamodb.Table('LifeGuardAI-EmergencySupplies')
        
        emergency_supplies = resource_requirements.get('emergency_supplies', {})
        supplies_prepared = 0
        preparation_details = {}
        
        for supply_type, quantity_needed in emergency_supplies.items():
            try:
                # Check available supplies
                response = supplies_table.query(
                    IndexName='SupplyTypeIndex',
                    KeyConditionExpression='supply_type = :type',
                    ExpressionAttributeValues={':type': supply_type}
                )
                
                total_available = sum(item.get('quantity_available', 0) for item in response['Items'])
                
                if total_available >= quantity_needed:
                    # Reserve supplies
                    quantity_reserved = min(total_available, quantity_needed)
                    
                    supplies_table.put_item(
                        Item={
                            'reservation_id': f"res_{int(datetime.utcnow().timestamp())}_{supply_type}",
                            'supply_type': supply_type,
                            'quantity_reserved': quantity_reserved,
                            'severity_level': severity_level,
                            'reservation_time': datetime.utcnow().isoformat(),
                            'status': 'reserved',
                            'ttl': int((datetime.utcnow() + timedelta(hours=48)).timestamp())
                        }
                    )
                    
                    supplies_prepared += 1
                    preparation_details[supply_type] = {
                        'quantity_needed': quantity_needed,
                        'quantity_reserved': quantity_reserved,
                        'reservation_time': datetime.utcnow().isoformat()
                    }
                    
            except Exception as e:
                logger.error(f"Failed to prepare supply {supply_type}: {str(e)}")
        
        return {
            'emergency_supplies_prepared': supplies_prepared,
            'supply_preparation_details': preparation_details
        }
        
    except Exception as e:
        logger.error(f"Error preparing emergency supplies: {str(e)}")
        return {'emergency_supplies_prepared': 0}

def notify_healthcare_facilities(activation_results: Dict, severity_results: Dict):
    """Send notifications to activated healthcare facilities"""
    try:
        severity_level = severity_results.get('severity_level', 1)
        disaster_type = severity_results.get('disaster_type', 'disaster')
        
        # Prepare notification message
        message = f"HEALTHCARE ALERT: {disaster_type.title()} response activated. Severity: {severity_level}. "
        message += f"Hospitals: {activation_results.get('hospitals_activated', 0)}, "
        message += f"Blood banks: {activation_results.get('blood_banks_activated', 0)}, "
        message += f"Ambulances: {activation_results.get('ambulances_dispatched', 0)}. "
        message += "Follow emergency protocols."
        
        # Send notifications to hospital contacts
        hospital_details = activation_results.get('hospital_activation_details', {})
        for hospital_id, details in hospital_details.items():
            contact = details.get('contact')
            if contact:
                try:
                    sns.publish(
                        PhoneNumber=contact,
                        Message=f"{message} Your facility: {details['beds_reserved']} beds, {details['icu_reserved']} ICU reserved.",
                        MessageAttributes={
                            'AWS.SNS.SMS.SenderID': {'DataType': 'String', 'StringValue': 'LifeGuard'}
                        }
                    )
                except Exception as e:
                    logger.error(f"Failed to notify hospital {hospital_id}: {str(e)}")
        
        # Send notifications to blood bank contacts
        blood_bank_details = activation_results.get('blood_bank_activation_details', {})
        for blood_bank_id, details in blood_bank_details.items():
            contact = details.get('contact')
            if contact:
                try:
                    units_info = ', '.join([f"{bt}: {qty}" for bt, qty in details['units_prepared'].items()])
                    sns.publish(
                        PhoneNumber=contact,
                        Message=f"{message} Your blood bank: Units prepared - {units_info}",
                        MessageAttributes={
                            'AWS.SNS.SMS.SenderID': {'DataType': 'String', 'StringValue': 'LifeGuard'}
                        }
                    )
                except Exception as e:
                    logger.error(f"Failed to notify blood bank {blood_bank_id}: {str(e)}")
        
        logger.info(f"Sent notifications to {len(hospital_details)} hospitals and {len(blood_bank_details)} blood banks")
        
    except Exception as e:
        logger.error(f"Error notifying healthcare facilities: {str(e)}")

def store_activation_records(activation_results: Dict, severity_results: Dict):
    """Store healthcare activation records"""
    try:
        activations_table = dynamodb.Table('LifeGuardAI-HealthcareActivations')
        
        activations_table.put_item(
            Item={
                'activation_id': f"healthcare_activation_{int(datetime.utcnow().timestamp())}",
                'timestamp': datetime.utcnow().isoformat(),
                'severity_level': severity_results.get('severity_level', 1),
                'disaster_type': severity_results.get('disaster_type', 'unknown'),
                'activation_results': activation_results,
                'severity_results': severity_results,
                'hospitals_activated': activation_results.get('hospitals_activated', 0),
                'blood_banks_activated': activation_results.get('blood_banks_activated', 0),
                'ambulances_dispatched': activation_results.get('ambulances_dispatched', 0),
                'status': 'completed',
                'ttl': int((datetime.utcnow() + timedelta(days=30)).timestamp())
            }
        )
        
    except Exception as e:
        logger.error(f"Error storing activation records: {str(e)}")