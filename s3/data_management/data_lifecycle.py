"""
LifeGuard AI - S3 Data Lifecycle Management

Manages data retention, archival, and cleanup policies for the LifeGuard AI platform.
Implements automated lifecycle management for different data types based on usage patterns.
"""

import boto3
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

class S3DataLifecycleManager:
    """Manages S3 data lifecycle policies for LifeGuard AI platform"""
    
    def __init__(self, region_name: str = 'ap-south-1'):
        self.s3_client = boto3.client('s3', region_name=region_name)
        self.lifecycle_policies = self._get_lifecycle_policies()
    
    def _get_lifecycle_policies(self) -> Dict:
        """Define lifecycle policies for different data types"""
        return {
            'raw_weather_data': {
                'transition_to_ia': 30,  # days
                'transition_to_glacier': 90,
                'expiration': 2555  # 7 years for compliance
            },
            'satellite_imagery': {
                'transition_to_ia': 7,
                'transition_to_glacier': 30,
                'expiration': 1825  # 5 years
            },
            'ml_models': {
                'transition_to_ia': 90,
                'transition_to_glacier': 365,
                'expiration': None  # Keep indefinitely
            },
            'prediction_results': {
                'transition_to_ia': 30,
                'transition_to_glacier': 180,
                'expiration': 1095  # 3 years
            },
            'logs': {
                'transition_to_ia': 7,
                'transition_to_glacier': 30,
                'expiration': 365  # 1 year
            },
            'training_data': {
                'transition_to_ia': 60,
                'transition_to_glacier': 180,
                'expiration': None  # Keep for retraining
            }
        }
    
    def create_lifecycle_configuration(self, bucket_name: str) -> bool:
        """Create lifecycle configuration for LifeGuard AI S3 bucket"""
        try:
            rules = []
            
            for data_type, policy in self.lifecycle_policies.items():
                rule = {
                    'ID': f'lifeguard-ai-{data_type.replace("_", "-")}',
                    'Status': 'Enabled',
                    'Filter': {
                        'Prefix': f'{data_type.replace("_", "-")}/'
                    },
                    'Transitions': []
                }
                
                # Add IA transition
                if policy['transition_to_ia']:
                    rule['Transitions'].append({
                        'Days': policy['transition_to_ia'],
                        'StorageClass': 'STANDARD_IA'
                    })
                
                # Add Glacier transition
                if policy['transition_to_glacier']:
                    rule['Transitions'].append({
                        'Days': policy['transition_to_glacier'],
                        'StorageClass': 'GLACIER'
                    })
                
                # Add expiration
                if policy['expiration']:
                    rule['Expiration'] = {
                        'Days': policy['expiration']
                    }
                
                rules.append(rule)
            
            # Apply lifecycle configuration
            self.s3_client.put_bucket_lifecycle_configuration(
                Bucket=bucket_name,
                LifecycleConfiguration={'Rules': rules}
            )
            
            logger.info(f"Lifecycle configuration applied to bucket: {bucket_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create lifecycle configuration: {str(e)}")
            return False
    
    def cleanup_expired_data(self, bucket_name: str, data_type: str) -> int:
        """Manually cleanup expired data based on policies"""
        try:
            policy = self.lifecycle_policies.get(data_type)
            if not policy or not policy.get('expiration'):
                return 0
            
            expiration_date = datetime.now() - timedelta(days=policy['expiration'])
            prefix = f'{data_type.replace("_", "-")}/'
            
            # List objects older than expiration date
            response = self.s3_client.list_objects_v2(
                Bucket=bucket_name,
                Prefix=prefix
            )
            
            deleted_count = 0
            if 'Contents' in response:
                for obj in response['Contents']:
                    if obj['LastModified'].replace(tzinfo=None) < expiration_date:
                        self.s3_client.delete_object(
                            Bucket=bucket_name,
                            Key=obj['Key']
                        )
                        deleted_count += 1
            
            logger.info(f"Cleaned up {deleted_count} expired objects from {data_type}")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Failed to cleanup expired data: {str(e)}")
            return 0
    
    def get_storage_metrics(self, bucket_name: str) -> Dict:
        """Get storage usage metrics by data type"""
        try:
            metrics = {}
            
            for data_type in self.lifecycle_policies.keys():
                prefix = f'{data_type.replace("_", "-")}/'
                
                response = self.s3_client.list_objects_v2(
                    Bucket=bucket_name,
                    Prefix=prefix
                )
                
                total_size = 0
                object_count = 0
                
                if 'Contents' in response:
                    for obj in response['Contents']:
                        total_size += obj['Size']
                        object_count += 1
                
                metrics[data_type] = {
                    'object_count': object_count,
                    'total_size_bytes': total_size,
                    'total_size_mb': round(total_size / (1024 * 1024), 2)
                }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Failed to get storage metrics: {str(e)}")
            return {}
    
    def optimize_storage_costs(self, bucket_name: str) -> Dict:
        """Analyze and suggest storage cost optimizations"""
        try:
            metrics = self.get_storage_metrics(bucket_name)
            suggestions = []
            
            for data_type, stats in metrics.items():
                policy = self.lifecycle_policies[data_type]
                
                # Suggest optimizations based on usage patterns
                if stats['total_size_mb'] > 1000:  # > 1GB
                    if policy['transition_to_ia'] > 30:
                        suggestions.append({
                            'data_type': data_type,
                            'suggestion': 'Consider reducing IA transition to 30 days',
                            'potential_savings': 'Up to 40% on storage costs'
                        })
                
                if stats['object_count'] > 10000:
                    suggestions.append({
                        'data_type': data_type,
                        'suggestion': 'Consider data compression or aggregation',
                        'potential_savings': 'Reduced request costs and storage'
                    })
            
            return {
                'current_metrics': metrics,
                'optimization_suggestions': suggestions,
                'analysis_date': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to analyze storage costs: {str(e)}")
            return {}

def lambda_handler(event, context):
    """Lambda handler for automated lifecycle management"""
    try:
        bucket_name = event.get('bucket_name')
        action = event.get('action', 'create_lifecycle')
        
        if not bucket_name:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'bucket_name is required'})
            }
        
        manager = S3DataLifecycleManager()
        
        if action == 'create_lifecycle':
            success = manager.create_lifecycle_configuration(bucket_name)
            return {
                'statusCode': 200 if success else 500,
                'body': json.dumps({
                    'message': 'Lifecycle configuration created' if success else 'Failed to create lifecycle configuration'
                })
            }
        
        elif action == 'cleanup':
            data_type = event.get('data_type', 'logs')
            deleted_count = manager.cleanup_expired_data(bucket_name, data_type)
            return {
                'statusCode': 200,
                'body': json.dumps({
                    'message': f'Cleaned up {deleted_count} expired objects',
                    'data_type': data_type
                })
            }
        
        elif action == 'metrics':
            metrics = manager.get_storage_metrics(bucket_name)
            return {
                'statusCode': 200,
                'body': json.dumps(metrics)
            }
        
        elif action == 'optimize':
            analysis = manager.optimize_storage_costs(bucket_name)
            return {
                'statusCode': 200,
                'body': json.dumps(analysis)
            }
        
        else:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'Invalid action'})
            }
    
    except Exception as e:
        logger.error(f"Lambda execution failed: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }