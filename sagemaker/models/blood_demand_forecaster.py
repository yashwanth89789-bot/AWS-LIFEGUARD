"""
LifeGuard AI - Blood Demand Forecaster Model

ML model that predicts blood demand based on disaster severity and historical patterns.
Enables proactive blood bank preparation and donor activation.

Built for Indian blood banking system with regional blood type distributions.
"""

import boto3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import json
import logging

# ML Libraries
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from prophet import Prophet
import joblib

# SageMaker
import sagemaker
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.model import SKLearnModel

logger = logging.getLogger(__name__)

class BloodDemandForecaster:
    """
    Predicts blood demand for disaster preparedness and donor activation.
    
    Considers:
    - Disaster severity and type
    - Historical blood usage patterns
    - Regional blood type distributions
    - Seasonal variations in blood availability
    - Hospital capacity and trauma patterns
    """
    
    def __init__(self, region: str = "ap-south-1"):
        self.region = region
        self.s3_client = boto3.client('s3', region_name=region)
        self.sagemaker_session = sagemaker.Session()
        
        # Model components
        self.demand_model = None
        self.prophet_model = None
        self.scaler = StandardScaler()
        
        # Indian blood type distribution (approximate)
        self.blood_type_distribution = {
            'O+': 0.35,  # Most common in India
            'B+': 0.32,
            'A+': 0.22,
            'AB+': 0.07,
            'O-': 0.02,  # Universal donor, rare in India
            'B-': 0.015,
            'A-': 0.01,
            'AB-': 0.005  # Rarest
        }
        
        # Blood shelf life and usage patterns
        self.blood_shelf_life = {
            'whole_blood': 35,  # days
            'red_cells': 42,
            'platelets': 5,
            'plasma': 365,
            'cryoprecipitate': 365
        }
        
        # Disaster-specific blood demand multipliers
        self.disaster_demand_multipliers = {
            'earthquake': 3.5,  # High trauma, crush injuries
            'cyclone': 2.8,     # Flying debris, structural collapse
            'flood': 2.2,       # Drowning, infections, displacement
            'landslide': 3.0,   # Crush injuries, trauma
            'explosion': 4.0,   # Severe trauma, burns
            'fire': 2.5,        # Burns, smoke inhalation
            'accident': 2.0,    # Vehicle accidents, industrial
            'heatwave': 1.3,    # Dehydration, heat stroke
            'drought': 1.1      # Malnutrition, minimal direct trauma
        }
    
    def prepare_demand_features(self, 
                              severity_classification: Dict,
                              population_data: Dict,
                              hospital_data: Dict,
                              historical_data: Dict) -> np.ndarray:
        """
        Prepare features for blood demand forecasting.
        
        Args:
            severity_classification: Output from severity classifier
            population_data: Population demographics
            hospital_data: Hospital capacity and blood bank data
            historical_data: Historical blood usage patterns
            
        Returns:
            Feature array for demand forecasting
        """
        features = []
        
        # Severity and disaster features
        severity_level = severity_classification.get('severity_level', 'low')
        severity_scores = {
            'minimal': 0.1, 'low': 0.3, 'moderate': 0.5, 
            'high': 0.7, 'critical': 0.9
        }
        features.append(severity_scores[severity_level])
        
        # Disaster type impact
        disaster_type = severity_classification.get('disaster_context', {}).get('disaster_type', 'flood')
        disaster_multiplier = self.disaster_demand_multipliers.get(disaster_type, 2.0)
        features.append(disaster_multiplier)
        
        # Population factors
        features.extend([
            population_data.get('total_population', 100000),
            population_data.get('population_density', 500),
            population_data.get('elderly_percentage', 0.08),
            population_data.get('children_percentage', 0.25),
            population_data.get('chronic_disease_prevalence', 0.15)
        ])
        
        # Healthcare infrastructure
        features.extend([
            hospital_data.get('total_hospitals', 5),
            hospital_data.get('trauma_centers', 1),
            hospital_data.get('icu_beds', 50),
            hospital_data.get('blood_bank_capacity', 1000),
            hospital_data.get('current_blood_stock', 500),
            hospital_data.get('average_daily_usage', 20)
        ])
        
        # Temporal features
        current_time = datetime.now()
        features.extend([
            current_time.month,
            current_time.weekday(),
            current_time.hour,
            self._get_seasonal_blood_availability(current_time.month)
        ])
        
        # Historical usage patterns
        features.extend([
            historical_data.get('avg_monthly_usage', 600),
            historical_data.get('peak_usage_last_year', 1200),
            historical_data.get('disaster_usage_multiplier', 2.5),
            historical_data.get('donor_response_rate', 0.3)
        ])
        
        # Regional factors
        features.extend([
            population_data.get('urban_percentage', 0.6),
            population_data.get('literacy_rate', 0.75),
            population_data.get('healthcare_access_index', 0.7),
            population_data.get('transportation_connectivity', 0.8)
        ])
        
        return np.array(features).reshape(1, -1)
    
    def forecast_blood_demand(self, 
                            severity_classification: Dict,
                            population_data: Dict,
                            hospital_data: Dict,
                            historical_data: Dict,
                            forecast_hours: int = 72) -> Dict:
        """
        Forecast blood demand for disaster preparedness.
        
        Args:
            severity_classification: Severity classification results
            population_data: Population demographics
            hospital_data: Hospital and blood bank data
            historical_data: Historical usage patterns
            forecast_hours: Hours to forecast ahead
            
        Returns:
            Blood demand forecast with donor activation recommendations
        """
        try:
            # Prepare features
            features = self.prepare_demand_features(
                severity_classification, population_data, hospital_data, historical_data
            )
            
            # Scale features
            if hasattr(self.scaler, 'mean_'):
                scaled_features = self.scaler.transform(features)
            else:
                scaled_features = features
            
            # Predict total blood demand
            if self.demand_model:
                total_demand = self.demand_model.predict(scaled_features)[0]
            else:
                total_demand = self._fallback_demand_prediction(
                    severity_classification, population_data
                )
            
            # Distribute demand by blood type
            blood_type_demands = self._distribute_demand_by_blood_type(total_demand)
            
            # Calculate time-series demand
            hourly_demand = self._calculate_hourly_demand_pattern(
                total_demand, forecast_hours, severity_classification
            )
            
            # Assess current supply vs demand
            supply_gap = self._calculate_supply_gap(
                blood_type_demands, hospital_data
            )
            
            # Generate donor activation recommendations
            donor_activation = self._generate_donor_activation_plan(
                supply_gap, population_data, historical_data
            )
            
            # Calculate confidence and risk factors
            confidence = self._calculate_forecast_confidence(
                severity_classification, historical_data
            )
            
            return {
                'total_demand_units': int(total_demand),
                'blood_type_demands': blood_type_demands,
                'hourly_demand_forecast': hourly_demand,
                'supply_gap_analysis': supply_gap,
                'donor_activation_plan': donor_activation,
                'forecast_confidence': confidence,
                'forecast_period_hours': forecast_hours,
                'forecast_timestamp': datetime.utcnow().isoformat(),
                'disaster_context': {
                    'severity_level': severity_classification.get('severity_level'),
                    'disaster_type': severity_classification.get('disaster_context', {}).get('disaster_type'),
                    'affected_population': severity_classification.get('impact_estimates', {}).get('estimated_affected_population', 0)
                },
                'recommendations': self._generate_blood_bank_recommendations(
                    blood_type_demands, supply_gap, hospital_data
                )
            }
            
        except Exception as e:
            logger.error(f"Error in blood demand forecasting: {str(e)}")
            return self._get_default_forecast(severity_classification)
    
    def train_model(self, training_data_s3_path: str) -> Dict:
        """
        Train the blood demand forecasting model.
        
        Args:
            training_data_s3_path: S3 path to training dataset
            
        Returns:
            Training results and model metrics
        """
        try:
            # Load training data
            training_data = self._load_training_data(training_data_s3_path)
            
            # Prepare features and labels
            X, y = self._prepare_training_data(training_data)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train Random Forest model
            self.demand_model = RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
            
            self.demand_model.fit(X_train_scaled, y_train)
            
            # Evaluate model
            y_pred = self.demand_model.predict(X_test_scaled)
            
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Feature importance
            feature_importance = self.demand_model.feature_importances_
            
            # Train Prophet model for time series
            self._train_prophet_model(training_data)
            
            # Save model artifacts
            model_artifacts = self._save_model_artifacts()
            
            return {
                'model_version': datetime.utcnow().strftime('%Y%m%d_%H%M%S'),
                'mae': mae,
                'mse': mse,
                'r2_score': r2,
                'feature_importance': feature_importance.tolist(),
                'model_artifacts_s3_path': model_artifacts,
                'training_samples': len(X_train),
                'test_samples': len(X_test)
            }
            
        except Exception as e:
            logger.error(f"Error in model training: {str(e)}")
            raise
    
    def deploy_to_sagemaker(self, model_artifacts_path: str) -> str:
        """
        Deploy trained model to SageMaker endpoint.
        
        Args:
            model_artifacts_path: S3 path to model artifacts
            
        Returns:
            SageMaker endpoint name
        """
        try:
            # Create SageMaker model
            model = SKLearnModel(
                model_data=model_artifacts_path,
                role=sagemaker.get_execution_role(),
                entry_point='inference.py',
                framework_version='0.23-1',
                py_version='py3'
            )
            
            # Deploy to endpoint
            endpoint_name = f"lifeguard-blood-forecaster-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
            
            predictor = model.deploy(
                initial_instance_count=1,
                instance_type='ml.t2.medium',
                endpoint_name=endpoint_name
            )
            
            logger.info(f"Model deployed to endpoint: {endpoint_name}")
            return endpoint_name
            
        except Exception as e:
            logger.error(f"Error deploying to SageMaker: {str(e)}")
            raise
    
    # Helper methods
    def _get_seasonal_blood_availability(self, month: int) -> float:
        """Get seasonal blood availability factor."""
        # Blood donation patterns in India
        seasonal_factors = {
            1: 0.8, 2: 0.9, 3: 1.0,  # Winter - good donation weather
            4: 0.7, 5: 0.6, 6: 0.5,  # Summer - reduced donations
            7: 0.6, 8: 0.7, 9: 0.8,  # Monsoon - moderate donations
            10: 1.0, 11: 1.1, 12: 0.9  # Post-monsoon, festivals
        }
        return seasonal_factors.get(month, 0.8)
    
    def _distribute_demand_by_blood_type(self, total_demand: float) -> Dict[str, int]:
        """Distribute total demand across blood types."""
        blood_demands = {}
        
        for blood_type, percentage in self.blood_type_distribution.items():
            # Adjust for emergency usage patterns
            if blood_type in ['O+', 'O-']:  # Universal donors
                emergency_factor = 1.3
            elif blood_type in ['AB+', 'AB-']:  # Universal recipients
                emergency_factor = 0.8
            else:
                emergency_factor = 1.0
            
            demand = int(total_demand * percentage * emergency_factor)
            blood_demands[blood_type] = max(demand, 1)  # Minimum 1 unit
        
        return blood_demands
    
    def _calculate_hourly_demand_pattern(self, 
                                       total_demand: float,
                                       forecast_hours: int,
                                       severity_classification: Dict) -> List[Dict]:
        """Calculate hourly demand distribution."""
        hourly_pattern = []
        severity_level = severity_classification.get('severity_level', 'low')
        
        # Demand distribution patterns
        if severity_level in ['high', 'critical']:
            # Immediate high demand, then gradual decline
            peak_hours = 6
            for hour in range(forecast_hours):
                if hour < peak_hours:
                    demand_factor = 0.4 - (hour * 0.05)  # 40% to 15% in first 6 hours
                elif hour < 24:
                    demand_factor = 0.15 - ((hour - peak_hours) * 0.005)  # Gradual decline
                else:
                    demand_factor = 0.05  # Steady low demand
                
                hourly_demand = max(int(total_demand * demand_factor), 1)
                
                hourly_pattern.append({
                    'hour': hour,
                    'timestamp': (datetime.utcnow() + timedelta(hours=hour)).isoformat(),
                    'demand_units': hourly_demand,
                    'cumulative_demand': sum(p['demand_units'] for p in hourly_pattern) + hourly_demand
                })
        else:
            # More distributed demand for lower severity
            hourly_demand = max(int(total_demand / forecast_hours), 1)
            cumulative = 0
            
            for hour in range(forecast_hours):
                cumulative += hourly_demand
                hourly_pattern.append({
                    'hour': hour,
                    'timestamp': (datetime.utcnow() + timedelta(hours=hour)).isoformat(),
                    'demand_units': hourly_demand,
                    'cumulative_demand': cumulative
                })
        
        return hourly_pattern
    
    def _calculate_supply_gap(self, 
                            blood_type_demands: Dict[str, int],
                            hospital_data: Dict) -> Dict:
        """Calculate supply gap for each blood type."""
        current_stock = hospital_data.get('blood_type_stock', {})
        supply_gap = {}
        
        for blood_type, demand in blood_type_demands.items():
            current_units = current_stock.get(blood_type, 0)
            gap = max(demand - current_units, 0)
            
            supply_gap[blood_type] = {
                'current_stock': current_units,
                'predicted_demand': demand,
                'supply_gap': gap,
                'gap_percentage': (gap / demand * 100) if demand > 0 else 0,
                'priority': 'critical' if gap > demand * 0.8 else 'high' if gap > demand * 0.5 else 'moderate' if gap > 0 else 'sufficient'
            }
        
        return supply_gap
    
    def _generate_donor_activation_plan(self, 
                                      supply_gap: Dict,
                                      population_data: Dict,
                                      historical_data: Dict) -> Dict:
        """Generate donor activation recommendations."""
        total_gap = sum(gap_info['supply_gap'] for gap_info in supply_gap.values())
        
        if total_gap == 0:
            return {
                'activation_needed': False,
                'message': 'Current blood stock is sufficient for predicted demand'
            }
        
        # Calculate donor activation requirements
        donor_response_rate = historical_data.get('donor_response_rate', 0.3)
        donors_needed = int(total_gap / donor_response_rate)
        
        # Prioritize by blood type criticality
        priority_activation = {}
        for blood_type, gap_info in supply_gap.items():
            if gap_info['supply_gap'] > 0:
                donors_for_type = int(gap_info['supply_gap'] / donor_response_rate)
                priority_activation[blood_type] = {
                    'donors_needed': donors_for_type,
                    'priority': gap_info['priority'],
                    'target_radius_km': 50 if gap_info['priority'] == 'critical' else 30,
                    'notification_urgency': 'immediate' if gap_info['priority'] == 'critical' else 'high'
                }
        
        return {
            'activation_needed': True,
            'total_donors_needed': donors_needed,
            'blood_type_specific': priority_activation,
            'activation_timeline': {
                'immediate': sum(1 for p in priority_activation.values() if p['priority'] == 'critical'),
                'within_6_hours': sum(1 for p in priority_activation.values() if p['priority'] == 'high'),
                'within_24_hours': sum(1 for p in priority_activation.values() if p['priority'] == 'moderate')
            },
            'estimated_response_rate': donor_response_rate,
            'recommended_incentives': self._get_donor_incentives(total_gap)
        }
    
    def _generate_blood_bank_recommendations(self, 
                                           blood_type_demands: Dict,
                                           supply_gap: Dict,
                                           hospital_data: Dict) -> List[str]:
        """Generate actionable recommendations for blood banks."""
        recommendations = []
        
        # Critical shortages
        critical_types = [bt for bt, info in supply_gap.items() if info['priority'] == 'critical']
        if critical_types:
            recommendations.append(f"URGENT: Activate emergency donors for {', '.join(critical_types)}")
        
        # Inventory management
        total_demand = sum(blood_type_demands.values())
        current_capacity = hospital_data.get('blood_bank_capacity', 1000)
        
        if total_demand > current_capacity * 0.8:
            recommendations.append("Consider expanding temporary blood storage capacity")
        
        # Inter-hospital coordination
        high_demand_types = [bt for bt, demand in blood_type_demands.items() if demand > 50]
        if len(high_demand_types) > 3:
            recommendations.append("Coordinate with nearby blood banks for resource sharing")
        
        # Donor scheduling
        recommendations.append("Schedule additional donation camps in the next 48 hours")
        
        # Quality control
        recommendations.append("Ensure rapid testing protocols are in place for emergency donations")
        
        return recommendations
    
    def _get_donor_incentives(self, total_gap: int) -> List[str]:
        """Suggest donor incentives based on urgency."""
        incentives = ["Health checkup vouchers", "Transportation reimbursement"]
        
        if total_gap > 100:
            incentives.extend(["Priority healthcare access", "Tax benefits certificate"])
        
        if total_gap > 500:
            incentives.extend(["Cash incentive (₹500)", "Recognition certificate"])
        
        return incentives
    
    def _calculate_forecast_confidence(self, 
                                     severity_classification: Dict,
                                     historical_data: Dict) -> float:
        """Calculate confidence in the forecast."""
        base_confidence = 0.7
        
        # Adjust based on severity classification confidence
        severity_confidence = severity_classification.get('confidence', 0.5)
        
        # Adjust based on historical data availability
        data_quality = min(historical_data.get('data_completeness', 0.5), 1.0)
        
        # Adjust based on disaster type predictability
        disaster_type = severity_classification.get('disaster_context', {}).get('disaster_type', 'unknown')
        predictability_factors = {
            'earthquake': 0.6,  # Less predictable blood needs
            'cyclone': 0.8,     # More predictable patterns
            'flood': 0.7,
            'drought': 0.9,     # Very predictable
            'heatwave': 0.8
        }
        
        predictability = predictability_factors.get(disaster_type, 0.7)
        
        final_confidence = base_confidence * severity_confidence * data_quality * predictability
        return min(final_confidence, 0.95)  # Cap at 95%
    
    def _fallback_demand_prediction(self, 
                                  severity_classification: Dict,
                                  population_data: Dict) -> float:
        """Fallback prediction when model is not available."""
        severity_level = severity_classification.get('severity_level', 'low')
        affected_population = severity_classification.get('impact_estimates', {}).get('estimated_affected_population', 1000)
        
        # Simple rule-based prediction
        demand_per_affected = {
            'minimal': 0.01,
            'low': 0.05,
            'moderate': 0.15,
            'high': 0.30,
            'critical': 0.50
        }
        
        base_demand = affected_population * demand_per_affected[severity_level]
        return max(base_demand, 10)  # Minimum 10 units
    
    def _get_default_forecast(self, severity_classification: Dict) -> Dict:
        """Return default forecast in case of errors."""
        return {
            'total_demand_units': 100,
            'blood_type_demands': {bt: 10 for bt in self.blood_type_distribution.keys()},
            'hourly_demand_forecast': [],
            'supply_gap_analysis': {},
            'donor_activation_plan': {'activation_needed': False},
            'forecast_confidence': 0.1,
            'forecast_period_hours': 72,
            'forecast_timestamp': datetime.utcnow().isoformat(),
            'disaster_context': severity_classification.get('disaster_context', {}),
            'recommendations': ["Contact blood bank administrator for manual assessment"],
            'error': 'Fallback forecast due to model error'
        }
    
    def _train_prophet_model(self, training_data: pd.DataFrame):
        """Train Prophet model for time series forecasting."""
        # Placeholder - implement Prophet training
        pass
    
    def _load_training_data(self, s3_path: str) -> pd.DataFrame:
        """Load training data from S3."""
        # Placeholder - implement S3 data loading
        return pd.DataFrame()
    
    def _prepare_training_data(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features and labels for training."""
        # Placeholder - implement feature preparation
        return np.array([]), np.array([])
    
    def _save_model_artifacts(self) -> str:
        """Save model artifacts to S3."""
        # Placeholder - implement model saving
        return "s3://lifeguard-ai-models/blood-forecaster/"


# SageMaker inference entry point
def model_fn(model_dir):
    """Load model for SageMaker inference."""
    forecaster = BloodDemandForecaster()
    # Load saved model artifacts
    return forecaster

def input_fn(request_body, request_content_type):
    """Parse input data for SageMaker inference."""
    if request_content_type == 'application/json':
        return json.loads(request_body)
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data, model):
    """Make prediction using loaded model."""
    return model.forecast_blood_demand(
        severity_classification=input_data['severity_classification'],
        population_data=input_data['population_data'],
        hospital_data=input_data['hospital_data'],
        historical_data=input_data['historical_data'],
        forecast_hours=input_data.get('forecast_hours', 72)
    )

def output_fn(prediction, content_type):
    """Format prediction output for SageMaker."""
    if content_type == 'application/json':
        return json.dumps(prediction)
    else:
        raise ValueError(f"Unsupported content type: {content_type}")