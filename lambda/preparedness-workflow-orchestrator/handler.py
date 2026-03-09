"""
Preparedness Workflow Orchestrator Lambda Handler
Orchestrates automated disaster preparedness workflows and coordinates all services
"""
import json
import boto3
import logging
from typing import Dict, Any, List
from datetime import datetime, timedelta

logger = logging.getLogger()
logger.setLevel(logging.INFO)

lambda_client = boto3.client('lambda')
dynamodb = boto3.resource('dynamodb')
stepfunctions = boto3.client('stepfunctions')

# Workflow configurations
WORKFLOW_CONFIGS = {
    'disaster_prediction': {
        'enabled': True,
        'trigger_conditions': ['data_ingestion_complete'],
        'max_retries': 3,
        'timeout_minutes': 15
    },
    'severity_classification': {
        'enabled': True,
        'trigger_conditions': ['high_risk_prediction'],
        'max_retries': 2,
        'timeout_minutes': 10
    },
    'resource_activation': {
        'enabled': True,
        'trigger_conditions': ['moderate_severity_or_higher'],
        'max_retries': 3,
        'timeout_minutes': 20
    },
    'alert_distribution': {
        'enabled': True,
        'trigger_conditions': ['any_severity'],
        'max_retries': 5,
        'timeout_minutes': 5
    }
}

def lambda_handler(event: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Main handler for workflow orchestration
    """
    try:
        # Extract orchestration parameters
        workflow_type = event.get('workflow_type', 'full_preparedness')
        trigger_source = event.get('trigger_source', 'manual')
        workflow_data = event.get('workflow_data', {})
        
        # Execute workflow based on type
        if workflow_type == 'full_preparedness':
            orchestration_results = execute_full_preparedness_workflow(workflow_data)
        elif workflow_type == 'emergency_response':
            orchestration_results = execute_emergency_response_workflow(workflow_data)
        elif workflow_type == 'data_pipeline':
            orchestration_results = execute_data_pipeline_workflow(workflow_data)
        else:
            orchestration_results = execute_custom_workflow(workflow_type, workflow_data)
        
        # Store workflow execution results
        store_workflow_results(orchestration_results, workflow_type, trigger_source)
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                'orchestration_results': orchestration_results,
                'workflow_type': workflow_type,
                'trigger_source': trigger_source,
                'timestamp': datetime.utcnow().isoformat()
            })
        }
        
    except Exception as e:
        logger.error(f"Error in workflow orchestration: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': 'Workflow orchestration failed',
                'message': str(e)
            })
        }

def execute_full_preparedness_workflow(workflow_data: Dict) -> Dict:
    """Execute complete disaster preparedness workflow"""
    workflow_results = {
        'workflow_id': f"prep_workflow_{int(datetime.utcnow().timestamp())}",
        'start_time': datetime.utcnow().isoformat(),
        'steps_completed': [],
        'steps_failed': [],
        'overall_status': 'in_progress',
        'step_results': {}
    }
    
    try:
        # Step 1: Data Ingestion
        logger.info("Starting Step 1: Data Ingestion")
        data_ingestion_result = execute_step_with_retry(
            'LifeGuardAI-DataIngestion',
            {'data_source': 'all', 'force_update': True},
            'data_ingestion'
        )
        
        if data_ingestion_result['success']:
            workflow_results['steps_completed'].append('data_ingestion')
            workflow_results['step_results']['data_ingestion'] = data_ingestion_result
            
            # Step 2: Disaster Prediction (if new data available)
            ingestion_data = data_ingestion_result.get('result', {})
            if ingestion_data.get('new_data_available', False):
                logger.info("Starting Step 2: Disaster Prediction")
                prediction_result = execute_step_with_retry(
                    'LifeGuardAI-DisasterPredictor',
                    {
                        'data_sources': ['weather', 'satellite', 'historical'],
                        'prediction_horizon_hours': 72,
                        'locations': workflow_data.get('locations', [])
                    },
                    'disaster_prediction'
                )
                
                if prediction_result['success']:
                    workflow_results['steps_completed'].append('disaster_prediction')
                    workflow_results['step_results']['disaster_prediction'] = prediction_result
                    
                    prediction_data = prediction_result.get('result', {})
                    risk_score = prediction_data.get('prediction_results', {}).get('risk_score', 0)
                    
                    # Step 3: Severity Classification (if high risk)
                    if risk_score >= 0.6:
                        logger.info("Starting Step 3: Severity Classification")
                        severity_result = execute_step_with_retry(
                            'LifeGuardAI-SeverityClassifier',
                            {
                                'prediction_results': prediction_data.get('prediction_results', {}),
                                'trigger_source': 'workflow_orchestrator'
                            },
                            'severity_classification'
                        )
                        
                        if severity_result['success']:
                            workflow_results['steps_completed'].append('severity_classification')
                            workflow_results['step_results']['severity_classification'] = severity_result
                            
                            severity_data = severity_result.get('result', {})
                            severity_level = severity_data.get('severity_results', {}).get('severity_level', 1)
                            
                            # Step 4: Resource Activation (if moderate+ severity)
                            if severity_level >= 3:
                                logger.info("Starting Step 4: Healthcare Resource Activation")
                                resource_result = execute_step_with_retry(
                                    'LifeGuardAI-HealthcareResourceActivator',
                                    {
                                        'severity_results': severity_data.get('severity_results', {}),
                                        'trigger_source': 'workflow_orchestrator'
                                    },
                                    'resource_activation'
                                )
                                
                                if resource_result['success']:
                                    workflow_results['steps_completed'].append('resource_activation')
                                    workflow_results['step_results']['resource_activation'] = resource_result
                                else:
                                    workflow_results['steps_failed'].append('resource_activation')
                            
                            # Step 5: Alert Distribution (always execute for any severity)
                            logger.info("Starting Step 5: Alert Distribution")
                            alert_result = execute_step_with_retry(
                                'LifeGuardAI-AlertService',
                                {
                                    'severity_results': severity_data.get('severity_results', {}),
                                    'alert_type': 'disaster_warning',
                                    'target_audience': 'all'
                                },
                                'alert_distribution'
                            )
                            
                            if alert_result['success']:
                                workflow_results['steps_completed'].append('alert_distribution')
                                workflow_results['step_results']['alert_distribution'] = alert_result
                            else:
                                workflow_results['steps_failed'].append('alert_distribution')
                        else:
                            workflow_results['steps_failed'].append('severity_classification')
                else:
                    workflow_results['steps_failed'].append('disaster_prediction')
        else:
            workflow_results['steps_failed'].append('data_ingestion')
        
        # Determine overall status
        if len(workflow_results['steps_failed']) == 0:
            workflow_results['overall_status'] = 'completed'
        elif len(workflow_results['steps_completed']) > 0:
            workflow_results['overall_status'] = 'partial_success'
        else:
            workflow_results['overall_status'] = 'failed'
        
        workflow_results['end_time'] = datetime.utcnow().isoformat()
        workflow_results['duration_minutes'] = calculate_duration_minutes(
            workflow_results['start_time'], workflow_results['end_time']
        )
        
        return workflow_results
        
    except Exception as e:
        logger.error(f"Error in full preparedness workflow: {str(e)}")
        workflow_results['overall_status'] = 'failed'
        workflow_results['error'] = str(e)
        return workflow_results

def execute_emergency_response_workflow(workflow_data: Dict) -> Dict:
    """Execute emergency response workflow for immediate threats"""
    workflow_results = {
        'workflow_id': f"emergency_workflow_{int(datetime.utcnow().timestamp())}",
        'start_time': datetime.utcnow().isoformat(),
        'steps_completed': [],
        'steps_failed': [],
        'overall_status': 'in_progress'
    }
    
    try:
        severity_results = workflow_data.get('severity_results', {})
        severity_level = severity_results.get('severity_level', 5)  # Assume critical for emergency
        
        # Parallel execution for emergency response
        emergency_steps = []
        
        # Step 1: Immediate Alert Distribution
        logger.info("Emergency Step 1: Immediate Alert Distribution")
        alert_result = execute_step_with_retry(
            'LifeGuardAI-AlertService',
            {
                'severity_results': severity_results,
                'alert_type': 'evacuation_notice' if severity_level >= 5 else 'disaster_warning',
                'target_audience': 'all'
            },
            'emergency_alerts',
            max_retries=1  # Reduced retries for emergency
        )
        emergency_steps.append(('emergency_alerts', alert_result))
        
        # Step 2: Healthcare Resource Activation
        logger.info("Emergency Step 2: Healthcare Resource Activation")
        resource_result = execute_step_with_retry(
            'LifeGuardAI-HealthcareResourceActivator',
            {
                'severity_results': severity_results,
                'activation_type': 'emergency',
                'trigger_source': 'emergency_workflow'
            },
            'emergency_resource_activation',
            max_retries=1
        )
        emergency_steps.append(('emergency_resource_activation', resource_result))
        
        # Step 3: Blood Demand Forecasting and Donor Activation
        logger.info("Emergency Step 3: Blood Demand Forecasting")
        blood_forecast_result = execute_step_with_retry(
            'LifeGuardAI-BloodDemandForecaster',
            {
                'severity_results': severity_results,
                'forecast_horizon_hours': 24,  # Shorter horizon for emergency
                'trigger_source': 'emergency_workflow'
            },
            'emergency_blood_forecast',
            max_retries=1
        )
        emergency_steps.append(('emergency_blood_forecast', blood_forecast_result))
        
        # Process results
        for step_name, result in emergency_steps:
            if result['success']:
                workflow_results['steps_completed'].append(step_name)
                workflow_results['step_results'][step_name] = result
            else:
                workflow_results['steps_failed'].append(step_name)
        
        # Determine status
        if len(workflow_results['steps_failed']) == 0:
            workflow_results['overall_status'] = 'completed'
        elif len(workflow_results['steps_completed']) >= 2:  # At least alerts and resources
            workflow_results['overall_status'] = 'critical_success'
        else:
            workflow_results['overall_status'] = 'critical_failure'
        
        workflow_results['end_time'] = datetime.utcnow().isoformat()
        return workflow_results
        
    except Exception as e:
        logger.error(f"Error in emergency response workflow: {str(e)}")
        workflow_results['overall_status'] = 'critical_failure'
        workflow_results['error'] = str(e)
        return workflow_results

def execute_data_pipeline_workflow(workflow_data: Dict) -> Dict:
    """Execute data pipeline workflow for regular data processing"""
    workflow_results = {
        'workflow_id': f"data_pipeline_{int(datetime.utcnow().timestamp())}",
        'start_time': datetime.utcnow().isoformat(),
        'steps_completed': [],
        'steps_failed': [],
        'overall_status': 'in_progress'
    }
    
    try:
        # Step 1: Data Ingestion
        data_result = execute_step_with_retry(
            'LifeGuardAI-DataIngestion',
            workflow_data.get('ingestion_params', {'data_source': 'all'}),
            'data_ingestion'
        )
        
        if data_result['success']:
            workflow_results['steps_completed'].append('data_ingestion')
            workflow_results['step_results']['data_ingestion'] = data_result
            
            # Step 2: Prediction (if new data)
            ingestion_data = data_result.get('result', {})
            if ingestion_data.get('new_data_available', False):
                prediction_result = execute_step_with_retry(
                    'LifeGuardAI-DisasterPredictor',
                    workflow_data.get('prediction_params', {}),
                    'prediction'
                )
                
                if prediction_result['success']:
                    workflow_results['steps_completed'].append('prediction')
                    workflow_results['step_results']['prediction'] = prediction_result
                else:
                    workflow_results['steps_failed'].append('prediction')
        else:
            workflow_results['steps_failed'].append('data_ingestion')
        
        workflow_results['overall_status'] = 'completed' if not workflow_results['steps_failed'] else 'partial_success'
        workflow_results['end_time'] = datetime.utcnow().isoformat()
        
        return workflow_results
        
    except Exception as e:
        logger.error(f"Error in data pipeline workflow: {str(e)}")
        workflow_results['overall_status'] = 'failed'
        workflow_results['error'] = str(e)
        return workflow_results

def execute_custom_workflow(workflow_type: str, workflow_data: Dict) -> Dict:
    """Execute custom workflow based on type"""
    workflow_results = {
        'workflow_id': f"custom_{workflow_type}_{int(datetime.utcnow().timestamp())}",
        'workflow_type': workflow_type,
        'overall_status': 'not_implemented'
    }
    
    logger.warning(f"Custom workflow type '{workflow_type}' not implemented")
    return workflow_results

def execute_step_with_retry(function_name: str, payload: Dict, step_name: str, max_retries: int = 3) -> Dict:
    """Execute a workflow step with retry logic"""
    for attempt in range(max_retries + 1):
        try:
            logger.info(f"Executing {step_name} (attempt {attempt + 1}/{max_retries + 1})")
            
            response = lambda_client.invoke(
                FunctionName=function_name,
                InvocationType='RequestResponse',
                Payload=json.dumps(payload)
            )
            
            result = json.loads(response['Payload'].read().decode())
            
            if result.get('statusCode') == 200:
                return {
                    'success': True,
                    'result': json.loads(result.get('body', '{}')),
                    'attempt': attempt + 1,
                    'execution_time': datetime.utcnow().isoformat()
                }
            else:
                error_msg = result.get('body', {}).get('error', 'Unknown error')
                logger.warning(f"Step {step_name} failed on attempt {attempt + 1}: {error_msg}")
                
                if attempt == max_retries:
                    return {
                        'success': False,
                        'error': error_msg,
                        'attempts': attempt + 1,
                        'final_attempt_time': datetime.utcnow().isoformat()
                    }
                
                # Wait before retry (exponential backoff)
                import time
                time.sleep(2 ** attempt)
                
        except Exception as e:
            logger.error(f"Exception in step {step_name} attempt {attempt + 1}: {str(e)}")
            
            if attempt == max_retries:
                return {
                    'success': False,
                    'error': str(e),
                    'attempts': attempt + 1,
                    'final_attempt_time': datetime.utcnow().isoformat()
                }
            
            # Wait before retry
            import time
            time.sleep(2 ** attempt)
    
    return {'success': False, 'error': 'Max retries exceeded'}

def calculate_duration_minutes(start_time: str, end_time: str) -> float:
    """Calculate duration between two ISO timestamps in minutes"""
    try:
        start = datetime.fromisoformat(start_time.replace('Z', '+00:00'))
        end = datetime.fromisoformat(end_time.replace('Z', '+00:00'))
        duration = end - start
        return duration.total_seconds() / 60.0
    except Exception as e:
        logger.error(f"Error calculating duration: {str(e)}")
        return 0.0

def store_workflow_results(workflow_results: Dict, workflow_type: str, trigger_source: str):
    """Store workflow execution results"""
    try:
        workflows_table = dynamodb.Table('LifeGuardAI-WorkflowExecutions')
        
        workflows_table.put_item(
            Item={
                'workflow_id': workflow_results['workflow_id'],
                'workflow_type': workflow_type,
                'trigger_source': trigger_source,
                'start_time': workflow_results['start_time'],
                'end_time': workflow_results.get('end_time', datetime.utcnow().isoformat()),
                'overall_status': workflow_results['overall_status'],
                'steps_completed': workflow_results.get('steps_completed', []),
                'steps_failed': workflow_results.get('steps_failed', []),
                'duration_minutes': workflow_results.get('duration_minutes', 0),
                'step_results': workflow_results.get('step_results', {}),
                'error': workflow_results.get('error'),
                'ttl': int((datetime.utcnow() + timedelta(days=30)).timestamp())
            }
        )
        
        logger.info(f"Stored workflow execution results for {workflow_results['workflow_id']}")
        
    except Exception as e:
        logger.error(f"Error storing workflow results: {str(e)}")

# Workflow monitoring and health check functions
def get_workflow_status(workflow_id: str) -> Dict:
    """Get status of a specific workflow execution"""
    try:
        workflows_table = dynamodb.Table('LifeGuardAI-WorkflowExecutions')
        
        response = workflows_table.get_item(Key={'workflow_id': workflow_id})
        
        if 'Item' in response:
            return response['Item']
        else:
            return {'error': 'Workflow not found'}
            
    except Exception as e:
        logger.error(f"Error getting workflow status: {str(e)}")
        return {'error': str(e)}

def get_recent_workflow_metrics() -> Dict:
    """Get metrics for recent workflow executions"""
    try:
        workflows_table = dynamodb.Table('LifeGuardAI-WorkflowExecutions')
        
        # Get workflows from last 24 hours
        twenty_four_hours_ago = (datetime.utcnow() - timedelta(hours=24)).isoformat()
        
        response = workflows_table.scan(
            FilterExpression='start_time > :timestamp',
            ExpressionAttributeValues={':timestamp': twenty_four_hours_ago}
        )
        
        workflows = response['Items']
        
        metrics = {
            'total_workflows': len(workflows),
            'completed': len([w for w in workflows if w['overall_status'] == 'completed']),
            'failed': len([w for w in workflows if w['overall_status'] in ['failed', 'critical_failure']]),
            'partial_success': len([w for w in workflows if w['overall_status'] in ['partial_success', 'critical_success']]),
            'average_duration_minutes': sum(w.get('duration_minutes', 0) for w in workflows) / len(workflows) if workflows else 0,
            'workflow_types': {}
        }
        
        # Count by workflow type
        for workflow in workflows:
            wf_type = workflow.get('workflow_type', 'unknown')
            metrics['workflow_types'][wf_type] = metrics['workflow_types'].get(wf_type, 0) + 1
        
        return metrics
        
    except Exception as e:
        logger.error(f"Error getting workflow metrics: {str(e)}")
        return {'error': str(e)}