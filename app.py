import os
from flask import Flask, request, jsonify
from pymongo import MongoClient
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash
import tensorflow as tf
import numpy as np
from collections import deque
from bson import json_util
import json
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)

# --- Database Configuration & AI Model Loading (unchanged) ---
# ... (existing code for database and model loading)
mongo_uri = os.getenv("MONGO_URI")
db = None
MAX_HISTORY_RECORDS = 10
MAX_VITALS_RECORDS = 100 

if not mongo_uri:
    print("!!!!!! FATAL ERROR: MONGO_URI not found in .env file. Please set it. !!!!!!")
else:
    try:
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
        client.admin.command('ping')
        db_name = "secc_db"
        db = client[db_name]
        print(f"✅ MongoDB connection successful to database: '{db_name}'!")
        
        if "history" not in db.list_collection_names():
            db.create_collection("history", capped=True, size=100000, max=MAX_HISTORY_RECORDS)
        if "vitals" not in db.list_collection_names():
            db.create_collection("vitals", capped=True, size=500000, max=MAX_VITALS_RECORDS)

    except Exception as e:
        print(f"!!!!!! FATAL ERROR: Could not connect to MongoDB. !!!!!!")
        print(f"!!!!!! Reason: {e} !!!!!!")

try:
    model = tf.keras.models.load_model('fall_detection_model_v3.h5')
    print("AI Model loaded successfully!")
except Exception as e:
    print(f"!!!!!! FATAL ERROR: Could not load model 'fall_detection_model_v3.h5'. Reason: {e} !!!!!!")
    model = None

WINDOW_SIZE = 200
sensor_data_buffer = deque(maxlen=WINDOW_SIZE)

# --- User Authentication & Profile Routes (unchanged) ---
# ... (existing code for /register, /login, /profile)
@app.route('/register', methods=['POST'])
def register():
    if db is None: return jsonify({"error": "Database not connected"}), 500
    users = db.users
    data = request.get_json()
    fullName = data.get('fullName')
    email = data.get('email')
    username = data.get('username')
    password = data.get('password')
    if not all([fullName, email, username, password]):
        return jsonify({"error": "All fields are required"}), 400
    if users.find_one({'username': username}) or users.find_one({'email': email}):
        return jsonify({"error": "Username or email already exists"}), 409
    hashed_password = generate_password_hash(password)
    users.insert_one({
        'fullName': fullName, 'email': email, 'username': username, 
        'password': hashed_password, 'phone': "", 'dob': ""
    })
    db.live_state.insert_one({
        "username": username, "latest_vitals": {},
        "fall_alert_active": False, "updated_at": datetime.now(timezone.utc)
    })
    return jsonify({"message": "User registered successfully"}), 201

@app.route('/login', methods=['POST'])
def login():
    if db is None: return jsonify({"error": "Database not connected"}), 500
    users = db.users
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    user = users.find_one({'username': username})
    if user and check_password_hash(user['password'], password):
        return jsonify({"message": "Login successful", "username": user['username']}), 200
    return jsonify({"error": "Invalid username or password"}), 401

@app.route('/profile/<username>', methods=['GET'])
def get_profile(username):
    if db is None: return jsonify({"error": "Database not connected"}), 500
    user = db.users.find_one({'username': username})
    if user:
        return jsonify({k: user.get(k, '') for k in ['username', 'fullName', 'email', 'phone', 'dob']}), 200
    return jsonify({"error": "User not found"}), 404

@app.route('/profile', methods=['POST'])
def update_profile():
    if db is None: return jsonify({"error": "Database not connected"}), 500
    data = request.get_json()
    username = data.get('username')
    if not username: return jsonify({"error": "Username is required"}), 400
    update_data = {k: v for k, v in data.items() if v is not None and k != 'username'}
    result = db.users.update_one({'username': username}, {'$set': update_data})
    if result.matched_count > 0:
        return jsonify({"message": "Profile updated successfully"}), 200
    return jsonify({"error": "User not found"}), 404


# --- Data Processing and Status Routes ---
# ... (existing code for /data, /status, /dashboard_data, /history)
@app.route('/data', methods=['POST'])
def receive_data():
    if db is None: return jsonify({"error": "Database not connected"}), 500
    data = request.get_json()
    username = data.get('username')
    if not username: return jsonify({"error": "Username is required"}), 400

    current_state = db.live_state.find_one({"username": username})
    if not current_state:
        return jsonify({"error": "No live state found for this user."}), 404

    try:
        motion_reading = [data['accel_x'], data['accel_y'], data['accel_z'], data['gyro_x'], data['gyro_y'], data['gyro_z']]
        sensor_data_buffer.append(motion_reading)
        
        latest_vitals = { 'heart_rate': data.get('heart_rate'), 'spo2': data.get('spo2'), 'body_temp': data.get('body_temp') }
        db.live_state.update_one({"username": username}, {"$set": {"latest_vitals": latest_vitals, "updated_at": datetime.now(timezone.utc)}})
        save_vitals_to_db(username, latest_vitals)
        check_vitals_anomalies(username, latest_vitals)

        if model and len(sensor_data_buffer) == WINDOW_SIZE:
            prediction_prob = model.predict(np.expand_dims(np.array(sensor_data_buffer), axis=0), verbose=0)[0][0]
            
            if prediction_prob > 0.5 and not current_state.get('fall_alert_active'):
                db.live_state.update_one({"username": username}, {"$set": {"fall_alert_active": True}})
                confidence = f"{(prediction_prob * 100):.1f}%"
                save_event_to_db(username, "Fall Alert", f"Fall detected with {confidence} confidence.")
            elif prediction_prob <= 0.5 and current_state.get('fall_alert_active'):
                db.live_state.update_one({"username": username}, {"$set": {"fall_alert_active": False}})
                save_event_to_db(username, "Alert Cleared", "Normal activity detected.")
    except KeyError:
        pass 
    
    return jsonify({"status": "success"}), 200

@app.route('/status/<username>', methods=['GET'])
def get_status(username):
    if db is None: return jsonify({"error": "Database not connected"}), 500
    state = db.live_state.find_one({"username": username})
    if not state: return jsonify({"error": f"No state found for user {username}"}), 404

    fall_alert_active = state.get('fall_alert_active', False)
    latest_vitals = state.get('latest_vitals', {})
    
    fall_prediction = 1 if fall_alert_active else 0
    fall_text = "Fall Detected" if fall_alert_active else "Normal Activity"
    vitals_status = check_vitals_anomalies(username, latest_vitals, check_only=True)
    
    return jsonify({
        "fall_detection": { "prediction": fall_prediction, "prediction_text": fall_text, "confidence": 1.0 if fall_alert_active else 0.0 },
        "vitals_monitoring": { "latest_readings": latest_vitals, "alert": vitals_status }
    })

@app.route('/dashboard_data/<username>', methods=['GET'])
def get_dashboard_data(username):
    if db is None: return jsonify({"error": "Database not connected"}), 500
    user = db.users.find_one({'username': username})
    if not user: return jsonify({"error": "User not found"}), 404
    user_profile = { 'fullName': user.get('fullName'), 'email': user.get('email'), 'phone': user.get('phone', '') }
    recent_activities = list(db.history.find({'username': username}).sort([("$natural", -1)]).limit(5))
    vitals_data = list(db.vitals.find({'username': username}).sort([("$natural", -1)]).limit(MAX_VITALS_RECORDS))[::-1]
    return json.loads(json_util.dumps({
        "profile": user_profile, "recent_activities": recent_activities, "vitals_chart_data": vitals_data
    }))

@app.route('/history/<username>', methods=['GET'])
def get_history(username):
    if db is None: return jsonify({"error": "Database not connected"}), 500
    records = db.history.find({'username': username}).sort([("$natural", -1)]).limit(MAX_HISTORY_RECORDS)
    return json.loads(json_util.dumps(list(records)))

# **NEW**: Endpoint for the manual SOS button
@app.route('/sos', methods=['POST'])
def manual_sos():
    if db is None: return jsonify({"error": "Database not connected"}), 500
    data = request.get_json()
    username = data.get('username')
    if not username:
        return jsonify({"error": "Username is required to trigger an SOS"}), 400
    
    save_event_to_db(username, "Manual SOS Alert", "Emergency button pressed by caregiver.")
    # Also set the fall alert to active for immediate visual feedback on the dashboard
    db.live_state.update_one({"username": username}, {"$set": {"fall_alert_active": True}})
    
    return jsonify({"message": f"SOS alert triggered for user {username}"}), 200


@app.route('/reset', methods=['POST'])
def reset_state():
    if db is None: return jsonify({"error": "Database not connected"}), 500
    sensor_data_buffer.clear()
    db.live_state.update_many({}, {"$set": {"latest_vitals": {}, "fall_alert_active": False}})
    print("\n!!!!!!!!!!!!!!!!! GLOBAL LIVE STATE RESET !!!!!!!!!!!!!!!!!\n")
    return jsonify({"status": "success", "message": "System state has been reset."}), 200

# --- Helper Functions (unchanged) ---
# ... (existing code for check_vitals_anomalies, save_event_to_db, save_vitals_to_db)
def check_vitals_anomalies(username, vitals, check_only=False):
    hr = vitals.get('heart_rate'); spo2 = vitals.get('spo2')
    alert_status = {"status": "Normal", "message": "Vitals are within normal range."}
    if hr and (hr > 120 or hr < 50):
        alert_status = {"status": "Alert", "message": f"High/Low Heart Rate detected: {hr} BPM"}
        if not check_only and username: save_event_to_db(username, "Vitals Alert", alert_status["message"])
    if spo2 and spo2 < 92:
        alert_status = {"status": "Alert", "message": f"Low SpO2 detected: {spo2}%"}
        if not check_only and username: save_event_to_db(username, "Vitals Alert", alert_status["message"])
    return alert_status

def save_event_to_db(username, event, details):
    if db is None: return
    history_collection = db.history
    last_event = history_collection.find_one({"username": username, "event": event}, sort=[("$natural", -1)])
    if last_event and (datetime.now(timezone.utc) - last_event['timestamp']).total_seconds() < 60: return 
    history_collection.insert_one({ "username": username, "timestamp": datetime.now(timezone.utc), "event": event, "details": details })

def save_vitals_to_db(username, vitals):
    if db is None or not any(v for v in vitals.values()): return
    vitals_collection = db.vitals
    vitals_collection.insert_one({ "username": username, "timestamp": datetime.now(timezone.utc), "heart_rate": vitals.get('heart_rate'), "spo2": vitals.get('spo2'), "body_temp": vitals.get('body_temp')})
    

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)

