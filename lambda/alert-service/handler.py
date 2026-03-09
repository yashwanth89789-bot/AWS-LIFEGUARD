"""
Alert Service Lambda Handler
Sends multilingual SMS alerts to registered users based on disaster predictions
"""
import json
import boto3
import logging
from typing import Dict, Any, List
from datetime import datetime, timedelta

logger = logging.getLogger()
logger.setLevel(logging.INFO)

sns = boto3.client('sns')
dynamodb = boto3.resource('dynamodb')

# Multilingual alert templates - 12 Indian languages
ALERT_TEMPLATES = {
    'en': {
        'disaster_warning': "DISASTER ALERT: {disaster_type} predicted in your area. Severity: {severity}. Take precautions immediately. Stay safe.",
        'blood_donation_urgent': "URGENT: Blood donation needed for disaster response. Your {blood_type} blood type is critical. Visit nearest blood bank.",
        'hospital_preparation': "HOSPITAL ALERT: Prepare for {severity} disaster. Expected casualties: {casualties}. Activate emergency protocols.",
        'evacuation_notice': "EVACUATION NOTICE: Immediate evacuation recommended for {area}. Move to safer location. Follow official instructions."
    },
    'hi': {
        'disaster_warning': "आपदा चेतावनी: आपके क्षेत्र में {disaster_type} की भविष्यवाणी। गंभीरता: {severity}। तुरंत सावधानी बरतें। सुरक्षित रहें।",
        'blood_donation_urgent': "तत्काल: आपदा प्रतिक्रिया के लिए रक्तदान की आवश्यकता। आपका {blood_type} रक्त समूह महत्वपूर्ण है। निकटतम रक्त बैंक जाएं।",
        'hospital_preparation': "अस्पताल अलर्ट: {severity} आपदा की तैयारी करें। अपेक्षित हताहत: {casualties}। आपातकालीन प्रोटोकॉल सक्रिय करें।",
        'evacuation_notice': "निकासी सूचना: {area} के लिए तत्काल निकासी की सिफारिश। सुरक्षित स्थान पर जाएं। आधिकारिक निर्देशों का पालन करें।"
    },
    'te': {
        'disaster_warning': "విపత్తు హెచ్చరిక: మీ ప్రాంతంలో {disaster_type} అంచనా. తీవ్రత: {severity}. వెంటనే జాగ్రత్తలు తీసుకోండి. సురక్షితంగా ఉండండి।",
        'blood_donation_urgent': "అత్యవసరం: విపత్తు ప్రతిస్పందన కోసం రక्तदానం అవసరం. మీ {blood_type} రక्त వర्ग కీలకం. సమీప రక्त బ్యాంకుకు వెళ్లండి।",
        'hospital_preparation': "ఆసుపత్రి హెచ్చరిక: {severity} విపత్తుకు సిద్ధం అవ్వండి. ఊహించిన గాయాలు: {casualties}. అత్యవసర ప్రోటోకాల్‌లను సక్రియం చేయండి।",
        'evacuation_notice': "తరలింపు నోటీసు: {area} కోసం తక్షణ తరలింపు సిఫార్సు. సురక్షిత ప్రదేశానికి వెళ్లండి. అధికారిక సూచనలను అనుసరించండి।"
    },
    'ta': {
        'disaster_warning': "பேரிடர் எச்சரிக்கை: உங்கள் பகுதியில் {disaster_type} கணிக்கப்பட்டுள்ளது. தீவிரம்: {severity}. உடனடியாக முன்னெச்சரிக்கை நடவடிக்கைகள் எடுக்கவும்.",
        'blood_donation_urgent': "அவசரம்: பேரிடர் மறுமொழிக்காக இரத்த தானம் தேவை. உங்கள் {blood_type} இரத்த வகை முக்கியமானது. அருகிலுள்ள இரத்த வங்கிக்கு செல்லவும்.",
        'hospital_preparation': "மருத்துவமனை எச்சரிக்கை: {severity} பேரிடருக்கு தயாராகுங்கள். எதிர்பார்க்கப்படும் உயிரிழப்புகள்: {casualties}. அவசர நெறிமுறைகளை செயல்படுத்தவும்.",
        'evacuation_notice': "வெளியேற்ற அறிவிப்பு: {area} க்கு உடனடி வெளியேற்றம் பரிந்துரைக்கப்படுகிறது. பாதுகாப்பான இடத்திற்கு செல்லவும்."
    },
    'bn': {
        'disaster_warning': "দুর্যোগ সতর্কতা: আপনার এলাকায় {disaster_type} পূর্বাভাস। তীব্রতা: {severity}। অবিলম্বে সতর্কতা অবলম্বন করুন। নিরাপদ থাকুন।",
        'blood_donation_urgent': "জরুরি: দুর্যোগ মোকাবেলার জন্য রক্তদানের প্রয়োজন। আপনার {blood_type} রক্তের গ্রুপ গুরুত্বপূর্ণ। নিকটতম রক্তের ব্যাংকে যান।",
        'hospital_preparation': "হাসপাতাল সতর্কতা: {severity} দুর্যোগের জন্য প্রস্তুত হন। প্রত্যাশিত হতাহত: {casualties}। জরুরি প্রোটোকল সক্রিয় করুন।",
        'evacuation_notice': "সরিয়ে নেওয়ার বিজ্ঞপ্তি: {area} এর জন্য তাৎক্ষণিক সরিয়ে নেওয়ার সুপারিশ। নিরাপদ স্থানে চলে যান।"
    },
    'gu': {
        'disaster_warning': "આપત્તિ ચેતવણી: તમારા વિસ્તારમાં {disaster_type} ની આગાહી. ગંભીરતા: {severity}. તાત્કાલિક સાવચેતી રાખો. સુરક્ષિત રહો।",
        'blood_donation_urgent': "તાત્કાલિક: આપત્તિ પ્રતિસાદ માટે રક્તદાનની જરૂર. તમારો {blood_type} રક્ત પ્રકાર મહત્વપૂર્ણ છે. નજીકની રક્ત બેંકમાં જાઓ।",
        'hospital_preparation': "હોસ્પિટલ ચેતવણી: {severity} આપત્તિ માટે તૈયાર થાઓ. અપેક્ષિત જાનહાનિ: {casualties}. કટોકટી પ્રોટોકોલ સક્રિય કરો।",
        'evacuation_notice': "સ્થળાંતર સૂચના: {area} માટે તાત્કાલિક સ્થળાંતરની ભલામણ. સુરક્ષિત સ્થળે જાઓ. સત્તાવાર સૂચનાઓનું પાલન કરો।"
    },
    'kn': {
        'disaster_warning': "ವಿಪತ್ತು ಎಚ್ಚರಿಕೆ: ನಿಮ್ಮ ಪ್ರದೇಶದಲ್ಲಿ {disaster_type} ಮುನ್ಸೂಚನೆ. ತೀವ್ರತೆ: {severity}. ತಕ್ಷಣ ಮುನ್ನೆಚ್ಚರಿಕೆ ವಹಿಸಿ. ಸುರಕ್ಷಿತವಾಗಿರಿ।",
        'blood_donation_urgent': "ತುರ್ತು: ವಿಪತ್ತು ಪ್ರತಿಕ್ರಿಯೆಗಾಗಿ ರಕ್ತದಾನದ ಅವಶ್ಯಕತೆ. ನಿಮ್ಮ {blood_type} ರಕ್ತ ಪ್ರಕಾರ ನಿರ್ಣಾಯಕ. ಹತ್ತಿರದ ರಕ್ತ ಬ್ಯಾಂಕ್‌ಗೆ ಹೋಗಿ।",
        'hospital_preparation': "ಆಸ್ಪತ್ರೆ ಎಚ್ಚರಿಕೆ: {severity} ವಿಪತ್ತಿಗೆ ಸಿದ್ಧರಾಗಿ. ನಿರೀಕ್ಷಿತ ಸಾವುನೋವುಗಳು: {casualties}. ತುರ್ತು ಪ್ರೋಟೋಕಾಲ್‌ಗಳನ್ನು ಸಕ್ರಿಯಗೊಳಿಸಿ।",
        'evacuation_notice': "ಸ್ಥಳಾಂತರ ಸೂಚನೆ: {area} ಗೆ ತಕ್ಷಣ ಸ್ಥಳಾಂತರ ಶಿಫಾರಸು. ಸುರಕ್ಷಿತ ಸ್ಥಳಕ್ಕೆ ಹೋಗಿ। ಅಧಿಕೃತ ಸೂಚನೆಗಳನ್ನು ಅನುಸರಿಸಿ।"
    },
    'ml': {
        'disaster_warning': "ദുരന്ത മുന്നറിയിപ്പ്: നിങ്ങളുടെ പ്രദേശത്ത് {disaster_type} പ്രവചനം. തീവ്രത: {severity}. ഉടനടി മുൻകരുതലുകൾ എടുക്കുക. സുരക്ഷിതരായിരിക്കുക।",
        'blood_donation_urgent': "അടിയന്തിരം: ദുരന്ത പ്രതികരണത്തിനായി രക്തദാനം ആവശ്യം. നിങ്ങളുടെ {blood_type} രക്തഗ്രൂപ്പ് നിർണായകമാണ്. അടുത്തുള്ള രക്തബാങ്കിൽ പോകുക।",
        'hospital_preparation': "ആശുപത്രി മുന്നറിയിപ്പ്: {severity} ദുരന്തത്തിന് തയ്യാറാകുക. പ്രതീക്ഷിക്കുന്ന അപകടങ്ങൾ: {casualties}. അടിയന്തിര പ്രോട്ടോക്കോളുകൾ സജീവമാക്കുക।",
        'evacuation_notice': "ഒഴിപ്പിക്കൽ അറിയിപ്പ്: {area} യ്ക്ക് ഉടനടി ഒഴിപ്പിക്കൽ ശുപാർശ ചെയ്യുന്നു. സുരക്ഷിത സ്ഥലത്തേക്ക് പോകുക। ഔദ്യോഗിക നിർദ്ദേശങ്ങൾ പാലിക്കുക।"
    },
    'mr': {
        'disaster_warning': "आपत्ती इशारा: तुमच्या भागात {disaster_type} चा अंदाज. तीव्रता: {severity}. ताबडतोब खबरदारी घ्या. सुरक्षित राहा।",
        'blood_donation_urgent': "तातडीचे: आपत्ती प्रतिसादासाठी रक्तदानाची गरज. तुमचा {blood_type} रक्त गट महत्त्वाचा आहे. जवळच्या रक्त बँकेत जा।",
        'hospital_preparation': "रुग्णालय इशारा: {severity} आपत्तीसाठी तयार व्हा. अपेक्षित जीवितहानी: {casualties}. आपत्कालीन प्रोटोकॉल सक्रिय करा।",
        'evacuation_notice': "स्थलांतर सूचना: {area} साठी तातडीने स्थलांतराची शिफारस. सुरक्षित ठिकाणी जा। अधिकृत सूचनांचे पालन करा।"
    },
    'pa': {
        'disaster_warning': "ਆਫ਼ਤ ਚੇਤਾਵਨੀ: ਤੁਹਾਡੇ ਖੇਤਰ ਵਿੱਚ {disaster_type} ਦੀ ਭਵਿੱਖਬਾਣੀ। ਗੰਭੀਰਤਾ: {severity}। ਤੁਰੰਤ ਸਾਵਧਾਨੀ ਵਰਤੋ। ਸੁਰੱਖਿਤ ਰਹੋ।",
        'blood_donation_urgent': "ਤੁਰੰਤ: ਆਫ਼ਤ ਜਵਾਬ ਲਈ ਖੂਨ ਦਾਨ ਦੀ ਲੋੜ। ਤੁਹਾਡਾ {blood_type} ਖੂਨ ਗਰੁੱਪ ਮਹੱਤਵਪੂਰਨ ਹੈ। ਨੇੜਲੇ ਬਲੱਡ ਬੈਂਕ ਜਾਓ।",
        'hospital_preparation': "ਹਸਪਤਾਲ ਚੇਤਾਵਨੀ: {severity} ਆਫ਼ਤ ਲਈ ਤਿਆਰ ਹੋਵੋ। ਸੰਭਾਵਿਤ ਜਾਨੀ ਨੁਕਸਾਨ: {casualties}। ਐਮਰਜੈਂਸੀ ਪ੍ਰੋਟੋਕੋਲ ਸਰਗਰਮ ਕਰੋ।",
        'evacuation_notice': "ਬੇਦਖਲੀ ਨੋਟਿਸ: {area} ਲਈ ਤੁਰੰਤ ਬੇਦਖਲੀ ਦੀ ਸਿਫਾਰਸ਼। ਸੁਰੱਖਿਤ ਸਥਾਨ ਤੇ ਜਾਓ। ਸਰਕਾਰੀ ਹਦਾਇਤਾਂ ਦਾ ਪਾਲਣ ਕਰੋ।"
    },
    'or': {
        'disaster_warning': "ବିପର୍ଯ୍ୟୟ ଚେତାବନୀ: ଆପଣଙ୍କ ଅଞ୍ଚଳରେ {disaster_type} ପୂର୍ବାନୁମାନ। ଗମ୍ଭୀରତା: {severity}। ତୁରନ୍ତ ସତର୍କତା ଅବଲମ୍ବନ କରନ୍ତୁ। ସୁରକ୍ଷିତ ରୁହନ୍ତୁ।",
        'blood_donation_urgent': "ଜରୁରୀ: ବିପର୍ଯ୍ୟୟ ମୁକାବିଲା ପାଇଁ ରକ୍ତଦାନ ଆବଶ୍ୟକ। ଆପଣଙ୍କର {blood_type} ରକ୍ତ ଗୋଷ୍ଠୀ ଗୁରୁତ୍ୱପୂର୍ଣ୍ଣ। ନିକଟସ୍ଥ ରକ୍ତ ବ୍ୟାଙ୍କକୁ ଯାଆନ୍ତୁ।",
        'hospital_preparation': "ଡାକ୍ତରଖାନା ଚେତାବନୀ: {severity} ବିପର୍ଯ୍ୟୟ ପାଇଁ ପ୍ରସ୍ତୁତ ହୁଅନ୍ତୁ। ଆଶଙ୍କିତ ଆହତ: {casualties}। ଜରୁରୀକାଳୀନ ପ୍ରୋଟୋକଲ ସକ୍ରିୟ କରନ୍ତୁ।",
        'evacuation_notice': "ସ୍ଥାନାନ୍ତର ବିଜ୍ଞପ୍ତି: {area} ପାଇଁ ତୁରନ୍ତ ସ୍ଥାନାନ୍ତରର ସୁପାରିଶ। ସୁରକ୍ଷିତ ସ୍ଥାନକୁ ଯାଆନ୍ତୁ। ସରକାରୀ ନିର୍ଦ୍ଦେଶ ପାଳନ କରନ୍ତୁ।"
    },
    'as': {
        'disaster_warning': "দুৰ্যোগ সতৰ্কবাণী: আপোনাৰ অঞ্চলত {disaster_type} পূৰ্বাভাস। তীব্ৰতা: {severity}। তৎক্ষণাৎ সাৱধানতা অৱলম্বন কৰক। সুৰক্ষিত থাকক।",
        'blood_donation_urgent': "জৰুৰী: দুৰ্যোগ মোকাবিলাৰ বাবে তেজদানৰ প্ৰয়োজন। আপোনাৰ {blood_type} তেজৰ গোট গুৰুত্বপূৰ্ণ। ওচৰৰ তেজ বেংকলৈ যাওক।",
        'hospital_preparation': "চিকিৎসালয় সতৰ্কবাণী: {severity} দুৰ্যোগৰ বাবে প্ৰস্তুত হওক। প্ৰত্যাশিত হতাহত: {casualties}। জৰুৰীকালীন প্ৰটোকল সক্ৰিয় কৰক।",
        'evacuation_notice': "স্থানান্তৰ জাননী: {area} ৰ বাবে তৎক্ষণাৎ স্থানান্তৰৰ পৰামৰ্শ। সুৰক্ষিত স্থানলৈ যাওক। চৰকাৰী নিৰ্দেশনা পালন কৰক।"
    },
    'ur': {
        'disaster_warning': "آفت کی وارننگ: آپ کے علاقے میں {disaster_type} کی پیشن گوئی۔ شدت: {severity}۔ فوری طور پر احتیاط کریں۔ محفوظ رہیں۔",
        'blood_donation_urgent': "فوری: آفت کے جواب کے لیے خون کی ضرورت۔ آپ کا {blood_type} خون کا گروپ اہم ہے۔ قریبی بلڈ بینک جائیں۔",
        'hospital_preparation': "ہسپتال الرٹ: {severity} آفت کے لیے تیار ہوں۔ متوقع جانی نقصان: {casualties}۔ ایمرجنسی پروٹوکول فعال کریں۔",
        'evacuation_notice': "انخلاء کی اطلاع: {area} کے لیے فوری انخلاء کی سفارش۔ محفوظ جگہ جائیں۔ سرکاری ہدایات کی پیروی کریں۔"
    }
}

def lambda_handler(event: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Main handler for alert service
    """
    try:
        # Extract alert parameters
        severity_results = event.get('severity_results', {})
        alert_type = event.get('alert_type', 'disaster_warning')
        target_audience = event.get('target_audience', 'general_public')
        location = event.get('location', {})
        
        # Generate and send alerts
        alert_results = send_alerts(severity_results, alert_type, target_audience, location)
        
        # Store alert records
        store_alert_records(alert_results, severity_results)
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                'alert_results': alert_results,
                'timestamp': datetime.utcnow().isoformat()
            })
        }
        
    except Exception as e:
        logger.error(f"Error in alert service: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': 'Alert service failed',
                'message': str(e)
            })
        }

def send_alerts(severity_results: Dict, alert_type: str, target_audience: str, location: Dict) -> Dict:
    """Send alerts to appropriate user groups"""
    alert_results = {
        'total_sent': 0,
        'successful_deliveries': 0,
        'failed_deliveries': 0,
        'audience_breakdown': {},
        'language_breakdown': {}
    }
    
    try:
        # Get target users based on audience and location
        target_users = get_target_users(target_audience, location, severity_results)
        
        # Send alerts to each user group
        for user_group, users in target_users.items():
            group_results = send_alerts_to_group(users, severity_results, alert_type, user_group)
            
            alert_results['total_sent'] += group_results['total_sent']
            alert_results['successful_deliveries'] += group_results['successful']
            alert_results['failed_deliveries'] += group_results['failed']
            alert_results['audience_breakdown'][user_group] = group_results
            
            # Merge language breakdown
            for lang, count in group_results.get('language_breakdown', {}).items():
                alert_results['language_breakdown'][lang] = \
                    alert_results['language_breakdown'].get(lang, 0) + count
        
        return alert_results
        
    except Exception as e:
        logger.error(f"Error sending alerts: {str(e)}")
        return alert_results

def get_target_users(target_audience: str, location: Dict, severity_results: Dict) -> Dict[str, List[Dict]]:
    """Get target users based on audience type and location"""
    target_users = {}
    
    try:
        users_table = dynamodb.Table('LifeGuardAI-Users')
        
        # Define audience filters
        audience_filters = {
            'general_public': {'user_type': 'citizen', 'notification_enabled': True},
            'authority_users': {'user_type': 'authority', 'notification_enabled': True},
            'hospital_users': {'user_type': 'hospital', 'notification_enabled': True},
            'ngo_users': {'user_type': 'ngo', 'notification_enabled': True},
            'donors': {'user_type': 'donor', 'consent_status': 'active'}
        }
        
        # Get users for each relevant audience
        if target_audience == 'all':
            audiences_to_query = list(audience_filters.keys())
        else:
            audiences_to_query = [target_audience]
        
        for audience in audiences_to_query:
            if audience in audience_filters:
                users = query_users_by_audience(users_table, audience, audience_filters[audience], location)
                if users:
                    target_users[audience] = users
        
        return target_users
        
    except Exception as e:
        logger.error(f"Error getting target users: {str(e)}")
        return {}

def query_users_by_audience(users_table, audience: str, filters: Dict, location: Dict) -> List[Dict]:
    """Query users by audience type and location"""
    try:
        # Build filter expression
        filter_expressions = []
        expression_values = {}
        
        for key, value in filters.items():
            filter_expressions.append(f"{key} = :{key}")
            expression_values[f":{key}"] = value
        
        # Add location filter if specified
        if location.get('latitude') and location.get('longitude'):
            # Simplified location filter - in production would use geospatial indexing
            lat_range = 0.5  # Approximately 50km radius
            lng_range = 0.5
            
            filter_expressions.extend([
                "latitude BETWEEN :min_lat AND :max_lat",
                "longitude BETWEEN :min_lng AND :max_lng"
            ])
            expression_values.update({
                ':min_lat': float(location['latitude']) - lat_range,
                ':max_lat': float(location['latitude']) + lat_range,
                ':min_lng': float(location['longitude']) - lng_range,
                ':max_lng': float(location['longitude']) + lng_range
            })
        
        # Execute query
        response = users_table.scan(
            FilterExpression=' AND '.join(filter_expressions),
            ExpressionAttributeValues=expression_values
        )
        
        return response['Items']
        
    except Exception as e:
        logger.error(f"Error querying users for audience {audience}: {str(e)}")
        return []

def send_alerts_to_group(users: List[Dict], severity_results: Dict, alert_type: str, user_group: str) -> Dict:
    """Send alerts to a specific user group"""
    group_results = {
        'total_sent': 0,
        'successful': 0,
        'failed': 0,
        'language_breakdown': {}
    }
    
    try:
        for user in users:
            # Prepare personalized message
            message = prepare_alert_message(user, severity_results, alert_type, user_group)
            
            # Send SMS
            try:
                phone_number = user.get('phone_number')
                if phone_number:
                    sns.publish(
                        PhoneNumber=phone_number,
                        Message=message,
                        MessageAttributes={
                            'AWS.SNS.SMS.SenderID': {'DataType': 'String', 'StringValue': 'LifeGuard'},
                            'AWS.SNS.SMS.SMSType': {'DataType': 'String', 'StringValue': 'Transactional'}
                        }
                    )
                    group_results['successful'] += 1
                    
                    # Track language usage
                    language = user.get('preferred_language', 'en')
                    group_results['language_breakdown'][language] = \
                        group_results['language_breakdown'].get(language, 0) + 1
                
            except Exception as e:
                logger.error(f"Failed to send alert to user {user.get('user_id')}: {str(e)}")
                group_results['failed'] += 1
            
            group_results['total_sent'] += 1
        
        return group_results
        
    except Exception as e:
        logger.error(f"Error sending alerts to group {user_group}: {str(e)}")
        return group_results

def prepare_alert_message(user: Dict, severity_results: Dict, alert_type: str, user_group: str) -> str:
    """Prepare personalized alert message"""
    try:
        language = user.get('preferred_language', 'en')
        
        # Get template for language and alert type
        templates = ALERT_TEMPLATES.get(language, ALERT_TEMPLATES['en'])
        template = templates.get(alert_type, templates['disaster_warning'])
        
        # Prepare template variables
        template_vars = {
            'disaster_type': get_localized_disaster_type(severity_results.get('disaster_type', 'disaster'), language),
            'severity': get_localized_severity(severity_results.get('severity_name', 'Unknown'), language),
            'blood_type': user.get('blood_type', ''),
            'casualties': severity_results.get('estimated_casualties', {}).get('estimated_injured', 'Unknown'),
            'area': user.get('area_name', 'your area')
        }
        
        # Format message
        message = template.format(**template_vars)
        
        # Add user-specific information
        if user_group == 'hospital_users':
            resource_info = severity_results.get('resource_requirements', {})
            if resource_info:
                blood_needed = resource_info.get('blood_units_needed', {}).get('total', 0)
                if blood_needed > 0:
                    message += f" Blood units needed: {blood_needed}"
        
        # Add opt-out information
        message += " Reply STOP to opt out."
        
        return message
        
    except Exception as e:
        logger.error(f"Error preparing alert message: {str(e)}")
        return f"DISASTER ALERT: Take immediate precautions. Severity: {severity_results.get('severity_name', 'Unknown')}. Stay safe."

def get_localized_disaster_type(disaster_type: str, language: str) -> str:
    """Get localized disaster type name"""
    disaster_translations = {
        'en': {
            'flood': 'Flood', 'cyclone': 'Cyclone', 'earthquake': 'Earthquake',
            'landslide': 'Landslide', 'drought': 'Drought', 'fire': 'Fire'
        },
        'hi': {
            'flood': 'बाढ़', 'cyclone': 'चक्रवात', 'earthquake': 'भूकंप',
            'landslide': 'भूस्खलन', 'drought': 'सूखा', 'fire': 'आग'
        },
        'te': {
            'flood': 'వరద', 'cyclone': 'తుఫాను', 'earthquake': 'భూకంపం',
            'landslide': 'కొండచరియలు', 'drought': 'కరువు', 'fire': 'అగ్ని'
        },
        'ta': {
            'flood': 'வெள்ளம்', 'cyclone': 'புயல்', 'earthquake': 'நிலநடுக்கம்',
            'landslide': 'நிலச்சரிவு', 'drought': 'வறட்சி', 'fire': 'தீ'
        },
        'bn': {
            'flood': 'বন্যা', 'cyclone': 'ঘূর্ণিঝড়', 'earthquake': 'ভূমিকম্প',
            'landslide': 'ভূমিধস', 'drought': 'খরা', 'fire': 'আগুন'
        },
        'gu': {
            'flood': 'પૂર', 'cyclone': 'ચક્રવાત', 'earthquake': 'ભૂકંપ',
            'landslide': 'ભૂસ્ખલન', 'drought': 'દુષ્કાળ', 'fire': 'આગ'
        },
        'kn': {
            'flood': 'ಪ್ರವಾಹ', 'cyclone': 'ಚಂಡಮಾರುತ', 'earthquake': 'ಭೂಕಂಪ',
            'landslide': 'ಭೂಕುಸಿತ', 'drought': 'ಬರ', 'fire': 'ಬೆಂಕಿ'
        },
        'ml': {
            'flood': 'വെള്ളപ്പൊക്കം', 'cyclone': 'ചുഴലിക്കാറ്റ്', 'earthquake': 'ഭൂകമ്പം',
            'landslide': 'മണ്ണിടിച്ചിൽ', 'drought': 'വരൾച്ച', 'fire': 'തീ'
        },
        'mr': {
            'flood': 'पूर', 'cyclone': 'चक्रीवादळ', 'earthquake': 'भूकंप',
            'landslide': 'भूस्खलन', 'drought': 'दुष्काळ', 'fire': 'आग'
        },
        'pa': {
            'flood': 'ਹੜ੍ਹ', 'cyclone': 'ਚੱਕਰਵਾਤ', 'earthquake': 'ਭੂਚਾਲ',
            'landslide': 'ਭੂਸਖਲਨ', 'drought': 'ਸੋਕਾ', 'fire': 'ਅੱਗ'
        },
        'or': {
            'flood': 'ବନ୍ୟା', 'cyclone': 'ଘୂର୍ଣ୍ଣିଝଡ଼', 'earthquake': 'ଭୂମିକମ୍ପ',
            'landslide': 'ଭୂସ୍ଖଳନ', 'drought': 'ମରୁଡ଼ି', 'fire': 'ଅଗ୍ନି'
        },
        'as': {
            'flood': 'বানপানী', 'cyclone': 'ঘূৰ্ণীবতাহ', 'earthquake': 'ভূমিকম্প',
            'landslide': 'ভূমিস্খলন', 'drought': 'খৰাং', 'fire': 'জুই'
        },
        'ur': {
            'flood': 'سیلاب', 'cyclone': 'طوفان', 'earthquake': 'زلزلہ',
            'landslide': 'لینڈ سلائیڈ', 'drought': 'خشک سالی', 'fire': 'آگ'
        }
    }
    
    translations = disaster_translations.get(language, disaster_translations['en'])
    return translations.get(disaster_type.lower(), disaster_type.title())

def get_localized_severity(severity_name: str, language: str) -> str:
    """Get localized severity level name"""
    severity_translations = {
        'en': {
            'minimal': 'Minimal', 'low': 'Low', 'moderate': 'Moderate',
            'high': 'High', 'critical': 'Critical'
        },
        'hi': {
            'minimal': 'न्यूनतम', 'low': 'कम', 'moderate': 'मध्यम',
            'high': 'उच्च', 'critical': 'गंभीर'
        },
        'te': {
            'minimal': 'కనిష్ట', 'low': 'తక్కువ', 'moderate': 'మధ్యస్థ',
            'high': 'అధిక', 'critical': 'క్రిటికల్'
        },
        'ta': {
            'minimal': 'குறைந்தபட்ச', 'low': 'குறைவு', 'moderate': 'மிதமான',
            'high': 'அதிக', 'critical': 'முக்கியமான'
        },
        'bn': {
            'minimal': 'ন্যূনতম', 'low': 'কম', 'moderate': 'মাঝারি',
            'high': 'উচ্চ', 'critical': 'সংকটজনক'
        },
        'gu': {
            'minimal': 'ન્યૂનતમ', 'low': 'ઓછું', 'moderate': 'મધ્યમ',
            'high': 'ઉચ્ચ', 'critical': 'ગંભીર'
        },
        'kn': {
            'minimal': 'ಕನಿಷ್ಠ', 'low': 'ಕಡಿಮೆ', 'moderate': 'ಮಧ್ಯಮ',
            'high': 'ಹೆಚ್ಚು', 'critical': 'ಗಂಭೀರ'
        },
        'ml': {
            'minimal': 'കുറഞ്ഞത്', 'low': 'കുറവ്', 'moderate': 'മിതമായ',
            'high': 'ഉയർന്ന', 'critical': 'ഗുരുതരമായ'
        },
        'mr': {
            'minimal': 'किमान', 'low': 'कमी', 'moderate': 'मध्यम',
            'high': 'जास्त', 'critical': 'गंभीर'
        },
        'pa': {
            'minimal': 'ਘੱਟੋ ਘੱਟ', 'low': 'ਘੱਟ', 'moderate': 'ਮੱਧਮ',
            'high': 'ਉੱਚ', 'critical': 'ਗੰਭੀਰ'
        },
        'or': {
            'minimal': 'ସର୍ବନିମ୍ନ', 'low': 'କମ୍', 'moderate': 'ମଧ୍ୟମ',
            'high': 'ଉଚ୍ଚ', 'critical': 'ଗୁରୁତର'
        },
        'as': {
            'minimal': 'নূন্যতম', 'low': 'কম', 'moderate': 'মধ্যমীয়া',
            'high': 'উচ্চ', 'critical': 'গুৰুতৰ'
        },
        'ur': {
            'minimal': 'کم سے کم', 'low': 'کم', 'moderate': 'درمیانہ',
            'high': 'زیادہ', 'critical': 'شدید'
        }
    }
    
    translations = severity_translations.get(language, severity_translations['en'])
    return translations.get(severity_name.lower(), severity_name.title())

def store_alert_records(alert_results: Dict, severity_results: Dict):
    """Store alert delivery records"""
    try:
        alerts_table = dynamodb.Table('LifeGuardAI-AlertRecords')
        
        alerts_table.put_item(
            Item={
                'alert_id': f"alert_{int(datetime.utcnow().timestamp())}",
                'timestamp': datetime.utcnow().isoformat(),
                'severity_level': severity_results.get('severity_level', 1),
                'disaster_type': severity_results.get('disaster_type', 'unknown'),
                'alert_results': alert_results,
                'total_sent': alert_results['total_sent'],
                'successful_deliveries': alert_results['successful_deliveries'],
                'failed_deliveries': alert_results['failed_deliveries'],
                'ttl': int((datetime.utcnow() + timedelta(days=90)).timestamp())
            }
        )
        
    except Exception as e:
        logger.error(f"Error storing alert records: {str(e)}")