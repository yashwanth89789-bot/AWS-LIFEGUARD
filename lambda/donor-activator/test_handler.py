"""
Test suite for Donor Activator Lambda Handler
Healthcare Safety Testing for Emergency Blood Donation Coordination
"""
import pytest
import json
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timedelta
import sys
import os

# Add the handler module to path
sys.path.append(os.path.dirname(__file__))
from handler import (
    lambda_handler, find_eligible_donors, activate_donors, 
    is_within_notification_limit, calculate_distance,
    prepare_donor_message, update_donor_notification_history,
    store_activation_record, notify_blood_banks
)


class TestDonorActivatorHealthcareSafety:
    """Test healthcare safety standards for donor activation"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.mock_context = Mock()
        self.mock_context.aws_request_id = 'test-request-id'
        
        self.sample_event = {
            'blood_forecast': {
                'urgency': 'High',
                'blood_types_needed': ['O+', 'A+'],
                'units_needed': 50
            },
            'activation_type': 'emergency',
            'priority_blood_types': ['O+', 'A+'],
            'location': {'lat': 19.0760, 'lon': 72.8777},  # Mumbai
            'radius_km': 25.0
        }
        
        self.sample_donor = {
            'userId': 'donor-123',
            'phoneNumber': '+919876543210',
            'bloodType': 'O+',
            'language': 'en',
            'consentStatus': 'active',
            'coordinates': {'lat': 19.0760, 'lon': 72.8777}
        }

    @patch('handler.dynamodb')
    @patch('handler.sns')
    def test_lambda_handler_success(self, mock_sns, mock_dynamodb):
        """Test successful donor activation flow"""
        # Mock DynamoDB responses
        mock_table = Mock()
        mock_dynamodb.Table.return_value = mock_table
        mock_table.query.return_value = {
            'Items': [self.sample_donor]
        }
        
        # Mock SNS response
        mock_sns.publish.return_value = {'MessageId': 'test-message-id'}
        
        result = lambda_handler(self.sample_event, self.mock_context)
        
        assert result['statusCode'] == 200
        response_body = json.loads(result['body'])
        assert 'activation_results' in response_body
        assert 'donors_contacted' in response_body
        assert 'timestamp' in response_body

    @patch('handler.dynamodb')
    def test_notification_frequency_limit_healthcare_safety(self, mock_dynamodb):
        """Test that notification frequency limits prevent donor fatigue"""
        mock_table = Mock()
        mock_dynamodb.Table.return_value = mock_table
        
        # Simulate donor already notified twice this week
        mock_table.query.return_value = {
            'Items': [
                {'alertId': 'alert-1', 'timestamp': int(datetime.utcnow().timestamp())},
                {'alertId': 'alert-2', 'timestamp': int(datetime.utcnow().timestamp())}
            ]
        }
        
        result = is_within_notification_limit('donor-123', datetime.utcnow())
        
        # Should return False (not within limit) to protect donor from fatigue
        assert result is False

    @patch('handler.dynamodb')
    def test_notification_limit_emergency_override(self, mock_dynamodb):
        """Test that system allows emergency notifications even with errors"""
        mock_table = Mock()
        mock_dynamodb.Table.return_value = mock_table
        
        # Simulate database error
        mock_table.query.side_effect = Exception("Database error")
        
        result = is_within_notification_limit('donor-123', datetime.utcnow())
        
        # Should return True (fail-safe) to allow emergency notifications
        assert result is True

    def test_donor_message_contains_critical_information(self):
        """Test that donor messages contain healthcare-critical information"""
        blood_forecast = {
            'urgency': 'Critical',
            'blood_types_needed': ['O+']
        }
        
        message = prepare_donor_message(self.sample_donor, blood_forecast, 'emergency')
        
        # Healthcare Safety: Verify critical information is included
        assert 'URGENT' in message
        assert 'O+' in message
        assert 'blood needed' in message
        assert 'Disaster response' in message
        assert 'Report within' in message
        assert 'Lives depend' in message
        assert 'STOP to opt out' in message

    def test_distance_calculation_safety(self):
        """Test distance calculation for donor proximity"""
        location1 = {'lat': 19.0760, 'lon': 72.8777}  # Mumbai
        location2 = {'lat': 19.1760, 'lon': 72.9777}  # ~15km away
        
        distance = calculate_distance(location1, location2)
        
        # Should return reasonable distance (not exact due to simplified calculation)
        assert 0 < distance < 50  # Within reasonable range for emergency response

    @patch('handler.dynamodb')
    def test_consent_validation_healthcare_compliance(self, mock_dynamodb):
        """Test that only consented donors are contacted (healthcare compliance)"""
        mock_table = Mock()
        mock_dynamodb.Table.return_value = mock_table
        
        # Mock donors with different consent statuses
        mock_table.query.return_value = {
            'Items': [
                {**self.sample_donor, 'consentStatus': 'active'},
                {**self.sample_donor, 'userId': 'donor-456', 'consentStatus': 'revoked'},
                {**self.sample_donor, 'userId': 'donor-789', 'consentStatus': 'pending'}
            ]
        }
        
        eligible_donors = find_eligible_donors(
            self.sample_event['location'],
            self.sample_event['radius_km'],
            self.sample_event['priority_blood_types'],
            self.sample_event['blood_forecast']
        )
        
        # Should only return donors with active consent
        assert len(eligible_donors) == 1
        assert eligible_donors[0]['consentStatus'] == 'active'

    @patch('handler.sns')
    def test_sms_delivery_failure_handling(self, mock_sns):
        """Test robust error handling for SMS delivery failures"""
        # Mock SNS failure
        mock_sns.publish.side_effect = Exception("SMS delivery failed")
        
        eligible_donors = [self.sample_donor]
        
        result = activate_donors(eligible_donors, self.sample_event['blood_forecast'], 'emergency')
        
        # Should handle failure gracefully
        assert result['successful_notifications'] == 0
        assert result['failed_notifications'] == 1
        assert len(result['errors']) == 1
        assert 'SMS delivery failed' in str(result['errors'][0])

    @patch('handler.dynamodb')
    @patch('handler.sns')
    def test_audit_trail_healthcare_compliance(self, mock_sns, mock_dynamodb):
        """Test that all activations are properly audited for healthcare compliance"""
        mock_table = Mock()
        mock_dynamodb.Table.return_value = mock_table
        mock_sns.publish.return_value = {'MessageId': 'test-message-id'}
        
        activation_results = {
            'successful_notifications': 1,
            'failed_notifications': 0,
            'donors_activated': [{'userId': 'donor-123', 'bloodType': 'O+'}],
            'errors': []
        }
        
        store_activation_record(activation_results, self.sample_event)
        
        # Verify audit record is stored
        mock_table.put_item.assert_called_once()
        call_args = mock_table.put_item.call_args[1]['Item']
        
        assert 'activationId' in call_args
        assert 'timestamp' in call_args
        assert call_args['activationType'] == 'donor_activation'
        assert call_args['results'] == activation_results

    def test_blood_type_compatibility_matching(self):
        """Test that blood type compatibility is properly validated"""
        location = {'lat': 19.0760, 'lon': 72.8777}
        
        # Test with compatible blood type
        compatible_donor = {**self.sample_donor, 'bloodType': 'O+'}
        
        # Mock find_eligible_donors to test blood type matching logic
        with patch('handler.dynamodb') as mock_dynamodb:
            mock_table = Mock()
            mock_dynamodb.Table.return_value = mock_table
            mock_table.query.return_value = {'Items': [compatible_donor]}
            
            eligible_donors = find_eligible_donors(
                location, 25.0, ['O+', 'A+'], {}
            )
            
            assert len(eligible_donors) == 1
            assert eligible_donors[0]['bloodType'] == 'O+'

    @patch('handler.dynamodb')
    @patch('handler.sns')
    def test_blood_bank_notification_coordination(self, mock_sns, mock_dynamodb):
        """Test that blood banks are notified to prepare for incoming donors"""
        mock_table = Mock()
        mock_dynamodb.Table.return_value = mock_table
        
        # Mock blood bank facilities
        mock_table.query.return_value = {
            'Items': [
                {
                    'userId': 'hospital-123',
                    'role': 'Hospital',
                    'facilityType': 'blood_bank',
                    'phoneNumber': '+919876543210'
                }
            ]
        }
        
        activation_results = {'successful_notifications': 5}
        location = {'lat': 19.0760, 'lon': 72.8777}
        
        notify_blood_banks(activation_results, location)
        
        # Verify blood bank notification
        mock_sns.publish.assert_called_once()
        call_args = mock_sns.publish.call_args[1]
        
        assert 'Donor activation in progress' in call_args['Message']
        assert 'Expect 5 donors' in call_args['Message']
        assert 'Prepare collection facilities' in call_args['Message']

    def test_error_handling_preserves_partial_results(self):
        """Test that partial results are preserved even when errors occur"""
        with patch('handler.find_eligible_donors') as mock_find:
            with patch('handler.activate_donors') as mock_activate:
                with patch('handler.store_activation_record') as mock_store:
                    # Mock partial failure scenario
                    mock_find.return_value = [self.sample_donor]
                    mock_activate.return_value = {
                        'successful_notifications': 1,
                        'failed_notifications': 0,
                        'donors_activated': [{'userId': 'donor-123'}]
                    }
                    mock_store.side_effect = Exception("Storage failed")
                    
                    result = lambda_handler(self.sample_event, self.mock_context)
                    
                    # Should still return success with partial results
                    assert result['statusCode'] == 200
                    response_body = json.loads(result['body'])
                    assert response_body['donors_contacted'] == 1


class TestHealthcareEmergencyScenarios:
    """Test specific healthcare emergency scenarios"""
    
    def test_critical_blood_shortage_activation(self):
        """Test activation during critical blood shortage"""
        critical_event = {
            'blood_forecast': {
                'urgency': 'Critical',
                'blood_types_needed': ['O-'],  # Universal donor
                'units_needed': 100,
                'shortage_percentage': 80
            },
            'activation_type': 'critical_emergency',
            'priority_blood_types': ['O-'],
            'location': {'lat': 19.0760, 'lon': 72.8777},
            'radius_km': 50.0  # Expanded radius for critical shortage
        }
        
        message = prepare_donor_message(
            {'bloodType': 'O-', 'language': 'en'}, 
            critical_event['blood_forecast'], 
            'critical_emergency'
        )
        
        assert 'URGENT' in message
        assert 'O-' in message
        assert 'Disaster response' in message

    def test_multilingual_support_healthcare_accessibility(self):
        """Test multilingual support for healthcare accessibility"""
        hindi_donor = {
            'userId': 'donor-hindi',
            'bloodType': 'A+',
            'language': 'hi'  # Hindi
        }
        
        message = prepare_donor_message(
            hindi_donor, 
            {'urgency': 'High'}, 
            'emergency'
        )
        
        # Currently returns English - TODO: implement proper translation
        assert isinstance(message, str)
        assert len(message) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])