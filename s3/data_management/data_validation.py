"""
LifeGuard AI - Data Validation and Quality Assurance

Validates incoming data quality, format compliance, and completeness
for the LifeGuard AI disaster preparedness platform.
"""

import boto3
import json
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import logging
import re
from io import StringIO

logger = logging.getLogger(__name__)

class DataValidator:
    """Validates data quality and format compliance for LifeGuard AI"""
    
    def __init__(self, region_name: str = 'ap-south-1'):
        self.s3_client = boto3.client('s3', region_name=region_name)
        self.validation_rules = self._get_validation_rules()
    
    def _get_validation_rules(self) -> Dict:
        """Define validation rules for different data types"""
        return {
            'weather_data': {
                'required_columns': ['timestamp', 'location', 'temperature', 'humidity', 'rainfall'],
                'data_types': {
                    'timestamp': 'datetime',
                    'location': 'string',
                    'temperature': 'float',
                    'humidity': 'float',
                    'rainfall': 'float'
                },
                'value_ranges': {
                    'temperature': (-10, 60),  # Celsius
                    'humidity': (0, 100),      # Percentage
                    'rainfall': (0, 1000)     # mm
                },
                'max_age_hours': 24
            },
            'satellite_imagery': {
                'supported_formats': ['.tiff', '.jpg', '.png'],
                'max_file_size_mb': 100,
                'min_resolution': (512, 512),
                'required_metadata': ['acquisition_date', 'coordinates', 'sensor_type']
            },
            'historical_disasters': {
                'required_columns': ['date', 'location', 'disaster_type', 'severity', 'casualties'],
                'data_types': {
                    'date': 'datetime',
                    'location': 'string',
                    'disaster_type': 'string',
                    'severity': 'string',
                    'casualties': 'int'
                },
                'allowed_values': {
                    'disaster_type': ['flood', 'cyclone', 'earthquake', 'drought', 'landslide'],
                    'severity': ['minimal', 'low', 'moderate', 'high', 'critical']
                }
            },
            'hospital_data': {
                'required_columns': ['hospital_id', 'name', 'location', 'capacity', 'specialties'],
                'data_types': {
                    'hospital_id': 'string',
                    'name': 'string',
                    'location': 'string',
                    'capacity': 'int',
                    'specialties': 'string'
                },
                'value_ranges': {
                    'capacity': (1, 10000)
                }
            }
        }
    
    def validate_csv_data(self, bucket_name: str, object_key: str, data_type: str) -> Dict:
        """Validate CSV data against defined rules"""
        try:
            # Get validation rules for data type
            rules = self.validation_rules.get(data_type)
            if not rules:
                return {'valid': False, 'error': f'No validation rules for data type: {data_type}'}
            
            # Read CSV from S3
            response = self.s3_client.get_object(Bucket=bucket_name, Key=object_key)
            csv_content = response['Body'].read().decode('utf-8')
            df = pd.read_csv(StringIO(csv_content))
            
            validation_results = {
                'valid': True,
                'errors': [],
                'warnings': [],
                'stats': {
                    'total_rows': len(df),
                    'total_columns': len(df.columns),
                    'null_values': df.isnull().sum().to_dict()
                }
            }
            
            # Check required columns
            missing_columns = set(rules['required_columns']) - set(df.columns)
            if missing_columns:
                validation_results['valid'] = False
                validation_results['errors'].append(f'Missing required columns: {missing_columns}')
            
            # Check data types
            if 'data_types' in rules:
                for column, expected_type in rules['data_types'].items():
                    if column in df.columns:
                        if expected_type == 'datetime':
                            try:
                                pd.to_datetime(df[column])
                            except:
                                validation_results['errors'].append(f'Column {column} is not valid datetime')
                        elif expected_type == 'float':
                            if not pd.api.types.is_numeric_dtype(df[column]):
                                validation_results['errors'].append(f'Column {column} is not numeric')
                        elif expected_type == 'int':
                            if not pd.api.types.is_integer_dtype(df[column]):
                                validation_results['errors'].append(f'Column {column} is not integer')
            
            # Check value ranges
            if 'value_ranges' in rules:
                for column, (min_val, max_val) in rules['value_ranges'].items():
                    if column in df.columns:
                        out_of_range = df[(df[column] < min_val) | (df[column] > max_val)]
                        if not out_of_range.empty:
                            validation_results['warnings'].append(
                                f'Column {column} has {len(out_of_range)} values outside range [{min_val}, {max_val}]'
                            )
            
            # Check allowed values
            if 'allowed_values' in rules:
                for column, allowed in rules['allowed_values'].items():
                    if column in df.columns:
                        invalid_values = df[~df[column].isin(allowed)][column].unique()
                        if len(invalid_values) > 0:
                            validation_results['errors'].append(
                                f'Column {column} has invalid values: {invalid_values.tolist()}'
                            )
            
            # Check data freshness for time-sensitive data
            if 'max_age_hours' in rules and 'timestamp' in df.columns:
                try:
                    latest_timestamp = pd.to_datetime(df['timestamp']).max()
                    age_hours = (datetime.now() - latest_timestamp).total_seconds() / 3600
                    if age_hours > rules['max_age_hours']:
                        validation_results['warnings'].append(
                            f'Data is {age_hours:.1f} hours old, exceeds maximum age of {rules["max_age_hours"]} hours'
                        )
                except:
                    validation_results['warnings'].append('Could not validate data freshness')
            
            if validation_results['errors']:
                validation_results['valid'] = False
            
            return validation_results
            
        except Exception as e:
            logger.error(f"CSV validation failed: {str(e)}")
            return {'valid': False, 'error': str(e)}
    
    def validate_image_data(self, bucket_name: str, object_key: str) -> Dict:
        """Validate satellite imagery and other image files"""
        try:
            rules = self.validation_rules.get('satellite_imagery', {})
            
            # Get object metadata
            response = self.s3_client.head_object(Bucket=bucket_name, Key=object_key)
            file_size_mb = response['ContentLength'] / (1024 * 1024)
            
            validation_results = {
                'valid': True,
                'errors': [],
                'warnings': [],
                'stats': {
                    'file_size_mb': round(file_size_mb, 2),
                    'content_type': response.get('ContentType', 'unknown')
                }
            }
            
            # Check file format
            file_extension = object_key.lower().split('.')[-1]
            if f'.{file_extension}' not in rules.get('supported_formats', []):
                validation_results['errors'].append(f'Unsupported file format: .{file_extension}')
            
            # Check file size
            max_size = rules.get('max_file_size_mb', 100)
            if file_size_mb > max_size:
                validation_results['errors'].append(f'File size {file_size_mb:.2f}MB exceeds maximum {max_size}MB')
            
            # Check required metadata
            metadata = response.get('Metadata', {})
            required_metadata = rules.get('required_metadata', [])
            missing_metadata = [key for key in required_metadata if key not in metadata]
            if missing_metadata:
                validation_results['warnings'].append(f'Missing metadata: {missing_metadata}')
            
            if validation_results['errors']:
                validation_results['valid'] = False
            
            return validation_results
            
        except Exception as e:
            logger.error(f"Image validation failed: {str(e)}")
            return {'valid': False, 'error': str(e)}
    
    def validate_json_data(self, bucket_name: str, object_key: str, schema: Optional[Dict] = None) -> Dict:
        """Validate JSON data structure and content"""
        try:
            # Read JSON from S3
            response = self.s3_client.get_object(Bucket=bucket_name, Key=object_key)
            json_content = response['Body'].read().decode('utf-8')
            data = json.loads(json_content)
            
            validation_results = {
                'valid': True,
                'errors': [],
                'warnings': [],
                'stats': {
                    'data_type': type(data).__name__,
                    'size_bytes': len(json_content)
                }
            }
            
            # Basic JSON structure validation
            if isinstance(data, dict):
                validation_results['stats']['keys_count'] = len(data.keys())
            elif isinstance(data, list):
                validation_results['stats']['items_count'] = len(data)
            
            # Schema validation if provided
            if schema:
                # Simple schema validation (can be extended with jsonschema library)
                if 'required_fields' in schema:
                    if isinstance(data, dict):
                        missing_fields = set(schema['required_fields']) - set(data.keys())
                        if missing_fields:
                            validation_results['errors'].append(f'Missing required fields: {missing_fields}')
            
            if validation_results['errors']:
                validation_results['valid'] = False
            
            return validation_results
            
        except json.JSONDecodeError as e:
            return {'valid': False, 'error': f'Invalid JSON format: {str(e)}'}
        except Exception as e:
            logger.error(f"JSON validation failed: {str(e)}")
            return {'valid': False, 'error': str(e)}
    
    def generate_data_quality_report(self, bucket_name: str, prefix: str = '') -> Dict:
        """Generate comprehensive data quality report for a bucket or prefix"""
        try:
            report = {
                'bucket_name': bucket_name,
                'prefix': prefix,
                'scan_date': datetime.now().isoformat(),
                'summary': {
                    'total_objects': 0,
                    'valid_objects': 0,
                    'invalid_objects': 0,
                    'warnings_count': 0
                },
                'details': []
            }
            
            # List objects in bucket
            paginator = self.s3_client.get_paginator('list_objects_v2')
            pages = paginator.paginate(Bucket=bucket_name, Prefix=prefix)
            
            for page in pages:
                if 'Contents' not in page:
                    continue
                
                for obj in page['Contents']:
                    object_key = obj['Key']
                    report['summary']['total_objects'] += 1
                    
                    # Determine data type and validate
                    if object_key.endswith('.csv'):
                        # Infer data type from path
                        data_type = self._infer_data_type_from_path(object_key)
                        validation_result = self.validate_csv_data(bucket_name, object_key, data_type)
                    elif object_key.lower().endswith(('.jpg', '.png', '.tiff')):
                        validation_result = self.validate_image_data(bucket_name, object_key)
                    elif object_key.endswith('.json'):
                        validation_result = self.validate_json_data(bucket_name, object_key)
                    else:
                        validation_result = {'valid': True, 'warnings': ['File type not validated']}
                    
                    # Update summary
                    if validation_result.get('valid', False):
                        report['summary']['valid_objects'] += 1
                    else:
                        report['summary']['invalid_objects'] += 1
                    
                    report['summary']['warnings_count'] += len(validation_result.get('warnings', []))
                    
                    # Add to details
                    report['details'].append({
                        'object_key': object_key,
                        'validation_result': validation_result,
                        'last_modified': obj['LastModified'].isoformat()
                    })
            
            return report
            
        except Exception as e:
            logger.error(f"Failed to generate data quality report: {str(e)}")
            return {'error': str(e)}
    
    def _infer_data_type_from_path(self, object_key: str) -> str:
        """Infer data type from S3 object path"""
        path_lower = object_key.lower()
        
        if 'weather' in path_lower:
            return 'weather_data'
        elif 'hospital' in path_lower:
            return 'hospital_data'
        elif 'disaster' in path_lower or 'historical' in path_lower:
            return 'historical_disasters'
        else:
            return 'unknown'

def lambda_handler(event, context):
    """Lambda handler for data validation"""
    try:
        bucket_name = event.get('bucket_name')
        object_key = event.get('object_key')
        data_type = event.get('data_type', 'unknown')
        action = event.get('action', 'validate')
        
        if not bucket_name:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'bucket_name is required'})
            }
        
        validator = DataValidator()
        
        if action == 'validate' and object_key:
            # Validate single object
            if object_key.endswith('.csv'):
                result = validator.validate_csv_data(bucket_name, object_key, data_type)
            elif object_key.lower().endswith(('.jpg', '.png', '.tiff')):
                result = validator.validate_image_data(bucket_name, object_key)
            elif object_key.endswith('.json'):
                result = validator.validate_json_data(bucket_name, object_key)
            else:
                result = {'valid': False, 'error': 'Unsupported file type'}
            
            return {
                'statusCode': 200,
                'body': json.dumps(result)
            }
        
        elif action == 'report':
            # Generate quality report
            prefix = event.get('prefix', '')
            report = validator.generate_data_quality_report(bucket_name, prefix)
            
            return {
                'statusCode': 200,
                'body': json.dumps(report)
            }
        
        else:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'Invalid action or missing parameters'})
            }
    
    except Exception as e:
        logger.error(f"Lambda execution failed: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }