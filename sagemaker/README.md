# LifeGuard AI - SageMaker ML Models

This directory contains the machine learning models for the LifeGuard AI disaster and emergency healthcare intelligence platform.

## Overview

LifeGuard AI uses AI to predict disaster severity in advance and automatically trigger healthcare preparedness before impact. The ML models analyze weather, rainfall, satellite, and historical disaster data to identify high-risk regions early.

## Models

### 1. Disaster Predictor (`models/disaster_predictor.py`)
- **Purpose**: Predicts potential disasters using weather, satellite, and historical data
- **Input**: Weather patterns, rainfall data, satellite imagery, historical disaster records
- **Output**: Disaster probability scores and risk classifications
- **Framework**: TensorFlow/Keras with SageMaker integration

### 2. Severity Classifier (`models/severity_classifier.py`)
- **Purpose**: Classifies predicted disasters into severity levels
- **Input**: Disaster prediction data, geographical factors, population density
- **Output**: Severity levels (Minimal, Low, Moderate, High, Critical)
- **Framework**: XGBoost with custom feature engineering

### 3. Blood Demand Forecaster (`models/blood_demand_forecaster.py`)
- **Purpose**: Predicts blood demand based on disaster severity and historical patterns
- **Input**: Disaster severity, population data, historical blood usage patterns
- **Output**: Blood unit requirements by type (A+, B+, O+, etc.)
- **Framework**: Time series forecasting with Prophet and scikit-learn

## Key Features

- **Multi-source Data Integration**: Weather, satellite, historical disaster data
- **Real-time Inference**: Low-latency predictions for emergency response
- **Scalable Architecture**: SageMaker endpoints for high availability
- **Model Versioning**: Automated model deployment and rollback capabilities
- **Privacy-First**: Anonymized data processing with ethical AI principles

## Data Sources

- **Weather Data**: IMD (India Meteorological Department) APIs
- **Satellite Data**: ISRO satellite imagery and remote sensing data
- **Historical Records**: Disaster management databases, hospital records
- **Geographical Data**: Population density, infrastructure mapping

## Deployment

Models are deployed as SageMaker endpoints with:
- Auto-scaling based on prediction demand
- A/B testing for model performance comparison
- Monitoring and alerting for model drift detection
- Regional deployment optimized for Indian data centers

## Built for Bharat

- Optimized for Indian disaster patterns (monsoons, cyclones, earthquakes)
- Low-bandwidth inference capabilities for rural connectivity
- Multilingual support for regional disaster terminology
- Privacy-compliant with Indian data protection regulations