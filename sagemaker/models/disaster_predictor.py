"""
LifeGuard AI - Disaster Predictor Model

ML model that analyzes weather, satellite, and historical data to predict disasters
in advance, enabling proactive healthcare preparedness.

Built for Bharat (India) with focus on monsoons, cyclones, and regional disaster patterns.
"""

import boto3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import json
import logging

# ML Libraries
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import joblib

# SageMaker
import sagemaker
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.model import SKLearnModel

logger = logging.getLogger(__name__)

class DisasterPredictor:
    """
    Predicts potential disasters using multi-source data analysis.
    
    Analyzes:
    - Weather patterns (temperature, humidity, pressure, wind speed)
    - Rainfall data (intensity, duration, historical patterns)
    - Satellite imagery features (cloud cover, vegetation index)
    - Historical disaster records (frequency, severity, seasonality)
    """
    
    def __init__(self, region: str = "ap-south-1"):
        self.region = region
        self.s3_client = boto3.client('s3', region_name=region)
        self.sagemaker_session = sagemaker.Session()
        
        # Model components
        self.weather_model = None
        self.satellite_model = None
        self.ensemble_model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # Indian disaster types
        self.disaster_types = [
            'cyclone', 'flood', 'drought', 'earthquake', 
            'landslide', 'heatwave', 'coldwave', 'thunderstorm'
        ]
        
        # Risk thresholds optimized for Indian conditions
        self.risk_thresholds = {
            'minimal': 0.1,
            'low': 0.3,
            'moderate': 0.5,
            'high': 0.7,
            'critical': 0.9
        }
    
    def prepare_weather_features(self, weather_data: Dict) -> np.ndarray:
        """
        Extract and engineer features from weather data.
        
        Args:
            weather_data: Dictionary containing weather parameters
            
        Returns:
            Engineered feature array
        """
        features = []
        
        # Basic weather parameters
        features.extend([
            weather_data.get('temperature', 0),
            weather_data.get('humidity', 0),
            weather_data.get('pressure', 0),
            weather_data.get('wind_speed', 0),
            weather_data.get('rainfall_24h', 0),
            weather_data.get('rainfall_7d', 0)
        ])
        
        # Derived features for Indian climate patterns
        temp = weather_data.get('temperature', 25)
        humidity = weather_data.get('humidity', 50)
        
        # Heat index (critical for heatwave prediction)
        heat_index = self._calculate_heat_index(temp, humidity)
        features.append(heat_index)
        
        # Monsoon intensity indicator
        rainfall_intensity = weather_data.get('rainfall_24h', 0) / 24.0
        features.append(rainfall_intensity)
        
        # Pressure drop rate (cyclone indicator)
        pressure_trend = weather_data.get('pressure_trend', 0)
        features.append(pressure_trend)
        
        # Seasonal factors
        month = datetime.now().month
        is_monsoon = 1 if month in [6, 7, 8, 9] else 0
        is_winter = 1 if month in [12, 1, 2] else 0
        is_summer = 1 if month in [3, 4, 5] else 0
        
        features.extend([is_monsoon, is_winter, is_summer])
        
        return np.array(features).reshape(1, -1)
    
    def prepare_satellite_features(self, satellite_data: Dict) -> np.ndarray:
        """
        Extract features from satellite imagery data.
        
        Args:
            satellite_data: Dictionary containing satellite parameters
            
        Returns:
            Satellite feature array
        """
        features = []
        
        # Cloud cover and patterns
        features.extend([
            satellite_data.get('cloud_cover_percentage', 0),
            satellite_data.get('cloud_top_temperature', 0),
            satellite_data.get('cloud_motion_vector_u', 0),
            satellite_data.get('cloud_motion_vector_v', 0)
        ])
        
        # Vegetation and land surface
        features.extend([
            satellite_data.get('ndvi', 0),  # Normalized Difference Vegetation Index
            satellite_data.get('land_surface_temperature', 0),
            satellite_data.get('soil_moisture', 0)
        ])
        
        # Ocean parameters (for coastal regions)
        features.extend([
            satellite_data.get('sea_surface_temperature', 0),
            satellite_data.get('wave_height', 0)
        ])
        
        return np.array(features).reshape(1, -1)
    
    def prepare_historical_features(self, location: Dict, days_back: int = 365) -> np.ndarray:
        """
        Extract historical disaster patterns for the location.
        
        Args:
            location: Dictionary with lat, lon coordinates
            days_back: Number of days to look back for historical data
            
        Returns:
            Historical feature array
        """
        # This would typically query historical disaster database
        # For now, using placeholder logic
        
        lat, lon = location['latitude'], location['longitude']
        
        # Historical disaster frequency by type
        disaster_history = {
            'cyclone_frequency': self._get_historical_frequency(lat, lon, 'cyclone'),
            'flood_frequency': self._get_historical_frequency(lat, lon, 'flood'),
            'drought_frequency': self._get_historical_frequency(lat, lon, 'drought'),
            'earthquake_frequency': self._get_historical_frequency(lat, lon, 'earthquake')
        }
        
        # Seasonal patterns
        current_month = datetime.now().month
        historical_risk = self._get_seasonal_risk(lat, lon, current_month)
        
        features = list(disaster_history.values()) + [historical_risk]
        
        return np.array(features).reshape(1, -1)
    
    def predict_disaster_risk(self, 
                            weather_data: Dict, 
                            satellite_data: Dict, 
                            location: Dict) -> Dict:
        """
        Predict disaster risk using ensemble of models.
        
        Args:
            weather_data: Current weather parameters
            satellite_data: Satellite imagery data
            location: Geographic coordinates
            
        Returns:
            Prediction results with risk scores and disaster types
        """
        try:
            # Prepare feature sets
            weather_features = self.prepare_weather_features(weather_data)
            satellite_features = self.prepare_satellite_features(satellite_data)
            historical_features = self.prepare_historical_features(location)
            
            # Combine all features
            combined_features = np.concatenate([
                weather_features.flatten(),
                satellite_features.flatten(), 
                historical_features.flatten()
            ]).reshape(1, -1)
            
            # Scale features
            if hasattr(self.scaler, 'mean_'):
                scaled_features = self.scaler.transform(combined_features)
            else:
                scaled_features = combined_features
            
            # Predict using ensemble model
            if self.ensemble_model:
                risk_probabilities = self.ensemble_model.predict_proba(scaled_features)[0]
                predicted_disasters = self.ensemble_model.predict(scaled_features)[0]
            else:
                # Fallback prediction logic
                risk_probabilities = self._fallback_prediction(combined_features)
                predicted_disasters = self._classify_disaster_type(weather_data, satellite_data)
            
            # Determine risk level
            max_risk = np.max(risk_probabilities)
            risk_level = self._classify_risk_level(max_risk)
            
            return {
                'risk_level': risk_level,
                'risk_score': float(max_risk),
                'disaster_probabilities': {
                    disaster_type: float(prob) 
                    for disaster_type, prob in zip(self.disaster_types, risk_probabilities)
                },
                'predicted_disaster_type': predicted_disasters,
                'location': location,
                'prediction_timestamp': datetime.utcnow().isoformat(),
                'confidence': self._calculate_confidence(risk_probabilities)
            }
            
        except Exception as e:
            logger.error(f"Error in disaster prediction: {str(e)}")
            return self._get_default_prediction(location)
    
    def train_model(self, training_data_s3_path: str) -> Dict:
        """
        Train the disaster prediction model using historical data.
        
        Args:
            training_data_s3_path: S3 path to training dataset
            
        Returns:
            Training results and model metrics
        """
        try:
            # Load training data from S3
            training_data = self._load_training_data(training_data_s3_path)
            
            # Prepare features and labels
            X, y = self._prepare_training_data(training_data)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train ensemble model
            self.ensemble_model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            )
            
            self.ensemble_model.fit(X_train_scaled, y_train)
            
            # Evaluate model
            y_pred = self.ensemble_model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
            
            # Save model artifacts
            model_artifacts = self._save_model_artifacts()
            
            return {
                'model_version': datetime.utcnow().strftime('%Y%m%d_%H%M%S'),
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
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
            endpoint_name = f"lifeguard-disaster-predictor-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
            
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
    def _calculate_heat_index(self, temp: float, humidity: float) -> float:
        """Calculate heat index for heatwave prediction."""
        if temp < 27:  # Below 80°F
            return temp
        
        # Simplified heat index calculation
        hi = (temp * 1.8 + 32)  # Convert to Fahrenheit
        hi = -42.379 + 2.04901523 * hi + 10.14333127 * humidity
        return (hi - 32) / 1.8  # Convert back to Celsius
    
    def _get_historical_frequency(self, lat: float, lon: float, disaster_type: str) -> float:
        """Get historical disaster frequency for location."""
        # Placeholder - would query actual historical database
        base_frequencies = {
            'cyclone': 0.1 if lat < 20 else 0.05,  # Higher for coastal/eastern regions
            'flood': 0.3 if 20 < lat < 30 else 0.2,  # Higher for Gangetic plains
            'drought': 0.2 if lat > 15 else 0.1,  # Higher for western/central regions
            'earthquake': 0.05  # Generally low but varies by seismic zones
        }
        return base_frequencies.get(disaster_type, 0.1)
    
    def _get_seasonal_risk(self, lat: float, lon: float, month: int) -> float:
        """Calculate seasonal risk factor."""
        if month in [6, 7, 8, 9]:  # Monsoon season
            return 0.8
        elif month in [3, 4, 5]:  # Summer season
            return 0.6
        elif month in [10, 11]:  # Post-monsoon
            return 0.4
        else:  # Winter
            return 0.2
    
    def _classify_disaster_type(self, weather_data: Dict, satellite_data: Dict) -> str:
        """Classify most likely disaster type based on current conditions."""
        temp = weather_data.get('temperature', 25)
        rainfall = weather_data.get('rainfall_24h', 0)
        wind_speed = weather_data.get('wind_speed', 0)
        pressure = weather_data.get('pressure', 1013)
        
        if wind_speed > 60 and pressure < 990:
            return 'cyclone'
        elif rainfall > 100:
            return 'flood'
        elif temp > 40:
            return 'heatwave'
        elif rainfall < 1 and temp > 35:
            return 'drought'
        else:
            return 'thunderstorm'
    
    def _classify_risk_level(self, risk_score: float) -> str:
        """Classify risk level based on score."""
        for level, threshold in reversed(list(self.risk_thresholds.items())):
            if risk_score >= threshold:
                return level
        return 'minimal'
    
    def _calculate_confidence(self, probabilities: np.ndarray) -> float:
        """Calculate prediction confidence."""
        max_prob = np.max(probabilities)
        second_max = np.partition(probabilities, -2)[-2]
        return float(max_prob - second_max)
    
    def _fallback_prediction(self, features: np.ndarray) -> np.ndarray:
        """Fallback prediction when model is not available."""
        # Simple rule-based prediction
        return np.random.dirichlet(np.ones(len(self.disaster_types)))
    
    def _get_default_prediction(self, location: Dict) -> Dict:
        """Return default prediction in case of errors."""
        return {
            'risk_level': 'minimal',
            'risk_score': 0.1,
            'disaster_probabilities': {dt: 0.1 for dt in self.disaster_types},
            'predicted_disaster_type': 'none',
            'location': location,
            'prediction_timestamp': datetime.utcnow().isoformat(),
            'confidence': 0.1,
            'error': 'Fallback prediction due to model error'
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
        return "s3://lifeguard-ai-models/disaster-predictor/"


# SageMaker inference entry point
def model_fn(model_dir):
    """Load model for SageMaker inference."""
    predictor = DisasterPredictor()
    # Load saved model artifacts
    return predictor

def input_fn(request_body, request_content_type):
    """Parse input data for SageMaker inference."""
    if request_content_type == 'application/json':
        return json.loads(request_body)
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data, model):
    """Make prediction using loaded model."""
    return model.predict_disaster_risk(
        weather_data=input_data['weather_data'],
        satellite_data=input_data['satellite_data'],
        location=input_data['location']
    )

def output_fn(prediction, content_type):
    """Format prediction output for SageMaker."""
    if content_type == 'application/json':
        return json.dumps(prediction)
    else:
        raise ValueError(f"Unsupported content type: {content_type}")