# LifeGuard AI - S3 Data Storage

This directory contains data files and management scripts for the LifeGuard AI disaster preparedness platform.

## Data Storage Architecture

### Raw Data Buckets
- **Weather Data**: Meteorological data from IMD and satellite sources
- **Satellite Imagery**: TIFF files for disaster monitoring and analysis
- **Historical Disaster Data**: CSV files with past disaster records
- **Population Data**: Demographic data for impact assessment

### Processed Data Buckets
- **ML Training Data**: Preprocessed datasets for model training
- **Model Artifacts**: Trained ML models (.pkl, .joblib, .tar.gz)
- **Prediction Results**: JSON files with disaster predictions
- **Analytics Data**: Aggregated data for dashboard visualization

### Configuration Data
- **Region Mappings**: Geographic boundary definitions
- **Hospital Registry**: Healthcare facility locations and capacities
- **Donor Database**: Anonymized donor location and availability data
- **Alert Templates**: Multilingual SMS templates

## File Organization

```
s3/
├── raw-data/
│   ├── weather/           # IMD weather data (.csv, .json)
│   ├── satellite/         # Satellite imagery (.tiff, .jpg)
│   ├── historical/        # Past disaster records (.csv)
│   └── demographics/      # Population and infrastructure data
├── processed-data/
│   ├── training/          # ML training datasets (.parquet, .avro)
│   ├── models/            # Trained models (.pkl, .joblib, .tar.gz)
│   ├── predictions/       # Prediction outputs (.json)
│   └── analytics/         # Dashboard data (.json, .csv)
├── config/
│   ├── regions.json       # Geographic boundaries
│   ├── hospitals.json     # Healthcare facility registry
│   ├── alert-templates/   # Multilingual SMS templates
│   └── thresholds.yaml    # Risk assessment thresholds
└── logs/
    ├── ingestion/         # Data ingestion logs (.log, .txt)
    ├── processing/        # ML processing logs
    └── alerts/            # Alert delivery logs
```

## Data Formats

### Supported File Types
- **Data Files**: .csv, .json, .parquet, .avro
- **Images**: .jpg, .png, .tiff (satellite imagery)
- **Models**: .pkl, .joblib, .tar.gz
- **Logs**: .log, .txt
- **Config**: .yaml, .json, .xml

### Data Privacy & Security
- All personally identifiable information (PII) is encrypted or anonymized
- Donor data uses hashed identifiers for privacy protection
- Access controls implemented via IAM roles and bucket policies
- Data retention policies follow Indian data protection regulations

## Usage Guidelines

1. **Raw Data**: Store incoming data in appropriate raw-data subdirectories
2. **Processing**: Use processed-data for ML pipeline outputs
3. **Configuration**: Update config files for system parameters
4. **Logging**: Monitor logs for data quality and processing issues
5. **Lifecycle**: Implement S3 lifecycle policies for cost optimization

## Integration Points

- **Lambda Functions**: Data ingestion and processing
- **SageMaker**: Model training and deployment
- **DynamoDB**: Metadata and prediction storage
- **EventBridge**: Automated data processing workflows
- **SNS**: Alert delivery based on processed data