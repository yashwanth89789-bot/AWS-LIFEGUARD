"""
LifeGuard AI - Severity Classifier Model

ML model that classifies predicted disasters into severity levels:
Minimal, Low, Moderate, High, Critical

Enables automated healthcare resource allocation based on predicted impact.
"""

import boto3
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import json
import logging

# ML Libraries
import xgboost as xgb
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# SageMaker
import sagemaker
from sagemaker.xgboost.estimator import XGBoost
from sagemaker.xgboost.model import XGBoostModel

logger = logging.getLogger(__name__)

class SeverityClassifier:
    """
    Classifies disaster severity to enable proactive healthcare resource allocation.
    
    Severity Levels:
    - Minimal: Local impact, minimal healthcare resources needed
    - Low: District-level impact, basic preparedness required
    - Moderate: Multi-district impact, significant resource mobilization
    - High: State-level impact, emergency resource deployment
    - Critical: Multi-state impact, national emergency response
    """
    
    def __init__(self, region: str = "ap-south-1"):
        self.region = region
        self.s3_client = boto3.client('s3', region_name=region)
        self.sagemaker_session = sagemaker.Session()
        
        # Model components
        self.xgb_model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # Severity levels
        self.severity_levels = ['minimal', 'low', 'moderate', 'high', 'critical']
        
        # Healthcare resource thresholds for each severity
        self.resource_thresholds = {
            'minimal': {
                'hospitals_needed': 1,
                'blood_units': 10,
                'ambulances': 2,
                'medical_staff': 5
            },
            'low': {
                'hospitals_needed': 3,
                'blood_units': 50,
                'ambulances': 10,
                'medical_staff': 25
            },
            'moderate': {
                'hospitals_needed': 10,
                'blood_units': 200,
                'ambulances': 30,
                'medical_staff': 100
            },
            'high': {
                'hospitals_needed': 25,
                'blood_units': 500,
                'ambulances': 75,
                'medical_staff': 300
            },
            'critical': {
                'hospitals_needed': 50,
                'blood_units': 1000,
                'ambulances': 150,
                'medical_staff': 750
            }
        }
    
    def prepare_severity_features(self, 
                                disaster_prediction: Dict,
                                geographical_data: Dict,
                                population_data: Dict) -> np.ndarray:
        """
        Prepare features for severity classification.
        
        Args:
            disaster_prediction: Output from disaster predictor
            geographical_data: Geographic and infrastructure data
            population_data: Population density and demographics
            
        Returns:
            Feature array for severity classification
        """
        features = []
        
        # Disaster prediction features
        features.extend([
            disaster_prediction.get('risk_score', 0),
            disaster_prediction.get('confidence', 0)
        ])
        
        # Disaster type encoding
        disaster_type = disaster_prediction.get('predicted_disaster_type', 'none')
        disaster_severity_weights = {
            'cyclone': 0.9,
            'earthquake': 0.95,
            'flood': 0.8,
            'drought': 0.6,
            'landslide': 0.7,
            'heatwave': 0.5,
            'coldwave': 0.4,
            'thunderstorm': 0.3
        }
        features.append(disaster_severity_weights.get(disaster_type, 0.3))
        
        # Geographical vulnerability factors
        features.extend([
            geographical_data.get('elevation', 0),
            geographical_data.get('distance_to_coast', 0),
            geographical_data.get('slope', 0),
            geographical_data.get('forest_cover_percentage', 0),
            geographical_data.get('water_body_proximity', 0)
        ])
        
        # Infrastructure vulnerability
        features.extend([
            geographical_data.get('road_density', 0),
            geographical_data.get('hospital_density', 0),
            geographical_data.get('communication_infrastructure', 0),
            geographical_data.get('power_grid_stability', 0)
        ])
        
        # Population vulnerability
        features.extend([
            population_data.get('population_density', 0),
            population_data.get('elderly_percentage', 0),
            population_data.get('children_percentage', 0),
            population_data.get('poverty_index', 0),
            population_data.get('literacy_rate', 0)
        ])
        
        # Economic factors
        features.extend([
            population_data.get('gdp_per_capita', 0),
            population_data.get('healthcare_access_index', 0),
            population_data.get('insurance_coverage', 0)
        ])
        
        # Seasonal and temporal factors
        current_time = datetime.now()
        features.extend([
            current_time.month,
            current_time.hour,
            1 if current_time.weekday() < 5 else 0,  # Weekday
            self._get_seasonal_vulnerability(current_time.month)
        ])
        
        # Historical impact factors
        historical_impact = self._get_historical_impact_score(
            geographical_data.get('latitude', 0),
            geographical_data.get('longitude', 0),
            disaster_type
        )
        features.append(historical_impact)
        
        return np.array(features).reshape(1, -1)
    
    def classify_severity(self, 
                         disaster_prediction: Dict,
                         geographical_data: Dict,
                         population_data: Dict) -> Dict:
        """
        Classify disaster severity and recommend resource allocation.
        
        Args:
            disaster_prediction: Disaster prediction results
            geographical_data: Geographic context
            population_data: Population demographics
            
        Returns:
            Severity classification with resource recommendations
        """
        try:
            # Prepare features
            features = self.prepare_severity_features(
                disaster_prediction, geographical_data, population_data
            )
            
            # Scale features
            if hasattr(self.scaler, 'mean_'):
                scaled_features = self.scaler.transform(features)
            else:
                scaled_features = features
            
            # Predict severity
            if self.xgb_model:
                severity_probs = self.xgb_model.predict_proba(scaled_features)[0]
                predicted_severity = self.xgb_model.predict(scaled_features)[0]
            else:
                # Fallback severity classification
                severity_probs, predicted_severity = self._fallback_severity_classification(
                    disaster_prediction, population_data
                )
            
            # Get severity level
            if isinstance(predicted_severity, (int, np.integer)):
                severity_level = self.severity_levels[predicted_severity]
            else:
                severity_level = predicted_severity
            
            # Calculate confidence
            confidence = float(np.max(severity_probs))
            
            # Get resource recommendations
            resource_recommendations = self._get_resource_recommendations(
                severity_level, population_data, geographical_data
            )
            
            # Calculate impact estimates
            impact_estimates = self._calculate_impact_estimates(
                severity_level, population_data, disaster_prediction
            )
            
            return {
                'severity_level': severity_level,
                'severity_score': float(np.max(severity_probs)),
                'confidence': confidence,
                'severity_probabilities': {
                    level: float(prob) 
                    for level, prob in zip(self.severity_levels, severity_probs)
                },
                'resource_recommendations': resource_recommendations,
                'impact_estimates': impact_estimates,
                'classification_timestamp': datetime.utcnow().isoformat(),
                'disaster_context': {
                    'disaster_type': disaster_prediction.get('predicted_disaster_type'),
                    'risk_score': disaster_prediction.get('risk_score'),
                    'location': disaster_prediction.get('location')
                }
            }
            
        except Exception as e:
            logger.error(f"Error in severity classification: {str(e)}")
            return self._get_default_severity_classification(disaster_prediction)
    
    def train_model(self, training_data_s3_path: str) -> Dict:
        """
        Train the severity classification model.
        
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
            
            # Encode labels
            y_encoded = self.label_encoder.fit_transform(y)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train XGBoost model
            self.xgb_model = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                objective='multi:softprob',
                num_class=len(self.severity_levels)
            )
            
            self.xgb_model.fit(X_train_scaled, y_train)
            
            # Evaluate model
            y_pred = self.xgb_model.predict(X_test_scaled)
            
            # Calculate metrics
            classification_rep = classification_report(
                y_test, y_pred, 
                target_names=self.severity_levels,
                output_dict=True
            )
            
            # Feature importance
            feature_importance = self.xgb_model.feature_importances_
            
            # Save model artifacts
            model_artifacts = self._save_model_artifacts()
            
            return {
                'model_version': datetime.utcnow().strftime('%Y%m%d_%H%M%S'),
                'accuracy': classification_rep['accuracy'],
                'weighted_avg': classification_rep['weighted avg'],
                'per_class_metrics': {
                    level: classification_rep[level] 
                    for level in self.severity_levels
                },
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
            # Create XGBoost model
            model = XGBoostModel(
                model_data=model_artifacts_path,
                role=sagemaker.get_execution_role(),
                entry_point='inference.py',
                framework_version='1.5-1'
            )
            
            # Deploy to endpoint
            endpoint_name = f"lifeguard-severity-classifier-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
            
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
    def _get_seasonal_vulnerability(self, month: int) -> float:
        """Get seasonal vulnerability factor."""
        seasonal_factors = {
            1: 0.3, 2: 0.3, 3: 0.5,  # Winter to summer transition
            4: 0.7, 5: 0.8, 6: 0.9,  # Summer and pre-monsoon
            7: 1.0, 8: 1.0, 9: 0.9,  # Monsoon peak
            10: 0.7, 11: 0.5, 12: 0.3  # Post-monsoon to winter
        }
        return seasonal_factors.get(month, 0.5)
    
    def _get_historical_impact_score(self, lat: float, lon: float, disaster_type: str) -> float:
        """Calculate historical impact score for location and disaster type."""
        # Placeholder - would query historical impact database
        base_impacts = {
            'cyclone': 0.8 if lat < 20 else 0.4,
            'earthquake': 0.9 if 25 < lat < 35 else 0.3,
            'flood': 0.7 if 20 < lat < 30 else 0.5,
            'drought': 0.6 if lat > 15 else 0.3
        }
        return base_impacts.get(disaster_type, 0.4)
    
    def _get_resource_recommendations(self, 
                                    severity_level: str,
                                    population_data: Dict,
                                    geographical_data: Dict) -> Dict:
        """Generate resource allocation recommendations."""
        base_resources = self.resource_thresholds[severity_level].copy()
        
        # Adjust based on population density
        population_factor = min(population_data.get('population_density', 100) / 1000, 3.0)
        
        # Adjust based on infrastructure
        infrastructure_factor = 1.0 / max(geographical_data.get('hospital_density', 0.1), 0.1)
        
        # Apply adjustments
        for resource, base_count in base_resources.items():
            adjusted_count = int(base_count * population_factor * infrastructure_factor)
            base_resources[resource] = max(adjusted_count, base_count)
        
        # Add specific recommendations
        base_resources.update({
            'emergency_shelters': base_resources['hospitals_needed'] * 5,
            'food_packets': int(population_data.get('population_density', 100) * 10),
            'water_tankers': base_resources['hospitals_needed'] * 2,
            'communication_units': max(5, base_resources['hospitals_needed']),
            'power_generators': base_resources['hospitals_needed'] * 3
        })
        
        return base_resources
    
    def _calculate_impact_estimates(self, 
                                  severity_level: str,
                                  population_data: Dict,
                                  disaster_prediction: Dict) -> Dict:
        """Calculate estimated impact metrics."""
        population = population_data.get('population_density', 100) * 100  # Rough population estimate
        
        impact_factors = {
            'minimal': {'affected': 0.01, 'displaced': 0.001, 'casualties': 0.0001},
            'low': {'affected': 0.05, 'displaced': 0.01, 'casualties': 0.001},
            'moderate': {'affected': 0.15, 'displaced': 0.05, 'casualties': 0.005},
            'high': {'affected': 0.35, 'displaced': 0.15, 'casualties': 0.02},
            'critical': {'affected': 0.60, 'displaced': 0.30, 'casualties': 0.05}
        }
        
        factors = impact_factors[severity_level]
        
        return {
            'estimated_affected_population': int(population * factors['affected']),
            'estimated_displaced_population': int(population * factors['displaced']),
            'estimated_casualties': int(population * factors['casualties']),
            'estimated_economic_loss_inr': int(population * factors['affected'] * 50000),  # ₹50k per affected person
            'recovery_time_days': {
                'minimal': 1, 'low': 7, 'moderate': 30, 
                'high': 90, 'critical': 365
            }[severity_level]
        }
    
    def _fallback_severity_classification(self, 
                                        disaster_prediction: Dict,
                                        population_data: Dict) -> Tuple[np.ndarray, str]:
        """Fallback classification when model is not available."""
        risk_score = disaster_prediction.get('risk_score', 0)
        population_density = population_data.get('population_density', 100)
        
        # Simple rule-based classification
        if risk_score > 0.8 and population_density > 1000:
            severity = 'critical'
        elif risk_score > 0.6:
            severity = 'high'
        elif risk_score > 0.4:
            severity = 'moderate'
        elif risk_score > 0.2:
            severity = 'low'
        else:
            severity = 'minimal'
        
        # Create probability distribution
        probs = np.zeros(len(self.severity_levels))
        severity_idx = self.severity_levels.index(severity)
        probs[severity_idx] = 0.8
        
        # Distribute remaining probability
        remaining_prob = 0.2
        for i in range(len(self.severity_levels)):
            if i != severity_idx:
                probs[i] = remaining_prob / (len(self.severity_levels) - 1)
        
        return probs, severity
    
    def _get_default_severity_classification(self, disaster_prediction: Dict) -> Dict:
        """Return default classification in case of errors."""
        return {
            'severity_level': 'low',
            'severity_score': 0.3,
            'confidence': 0.1,
            'severity_probabilities': {level: 0.2 for level in self.severity_levels},
            'resource_recommendations': self.resource_thresholds['low'],
            'impact_estimates': {
                'estimated_affected_population': 1000,
                'estimated_displaced_population': 100,
                'estimated_casualties': 10,
                'estimated_economic_loss_inr': 5000000,
                'recovery_time_days': 7
            },
            'classification_timestamp': datetime.utcnow().isoformat(),
            'disaster_context': disaster_prediction,
            'error': 'Fallback classification due to model error'
        }
    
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
        return "s3://lifeguard-ai-models/severity-classifier/"


# SageMaker inference entry point
def model_fn(model_dir):
    """Load model for SageMaker inference."""
    classifier = SeverityClassifier()
    # Load saved model artifacts
    return classifier

def input_fn(request_body, request_content_type):
    """Parse input data for SageMaker inference."""
    if request_content_type == 'application/json':
        return json.loads(request_body)
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data, model):
    """Make prediction using loaded model."""
    return model.classify_severity(
        disaster_prediction=input_data['disaster_prediction'],
        geographical_data=input_data['geographical_data'],
        population_data=input_data['population_data']
    )

def output_fn(prediction, content_type):
    """Format prediction output for SageMaker."""
    if content_type == 'application/json':
        return json.dumps(prediction)
    else:
        raise ValueError(f"Unsupported content type: {content_type}")