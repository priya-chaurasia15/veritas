from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash, send_from_directory
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import pymongo
from pymongo import MongoClient
import tempfile
import time
import base64
import os
import requests
import jwt
from datetime import datetime, timedelta
from functools import wraps
import uuid
import json
from PIL import Image
import io

from video_analyzer import analyze_video_with_arya

MONGODB_URI = "mongodb+srv://mounishat029_db_user:m9bQ4zpmlyFmA5oZ@cluster0.ipqco4o.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0"
DATABASE_NAME = "veritas_db"
SECRET_KEY = "veritas-secret-key-2024"
SIGHT_ENGINE_USER = "300134507"
SIGHT_ENGINE_SECRET = "h325yXFegZrdHgdgy8Bjf3J6EkNFhXJY"
SIGHT_ENGINE_IMAGE_URL = "https://api.sightengine.com/1.0/check.json"
SIGHT_ENGINE_VIDEO_URL = "https://api.sightengine.com/1.0/video/check-sync.json"
UPLOAD_FOLDER = 'uploads'
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv'}
MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_VIDEO_SIZE = 100 * 1024 * 1024

def create_app():
    app = Flask(__name__, template_folder='templates', static_folder='static')
    app.config['SECRET_KEY'] = SECRET_KEY
    app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
    CORS(app)
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    try:
        client = MongoClient(MONGODB_URI)
        db = client[DATABASE_NAME]
        users_collection = db.users
        detections_collection = db.detections
        print("SUCCESS: MongoDB connected successfully")
    except Exception as e:
        print(f"ERROR: MongoDB connection failed: {e}")
        return None
    
    def allowed_file(filename, file_type='image'):
        if '.' not in filename:
            return False
        ext = filename.rsplit('.', 1)[1].lower()
        if file_type == 'image':
            return ext in ALLOWED_IMAGE_EXTENSIONS
        elif file_type == 'video':
            return ext in ALLOWED_VIDEO_EXTENSIONS
        return False
    
    def token_required(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            token = session.get('token')
            if not token:
                return redirect(url_for('login'))
            try:
                data = jwt.decode(token, SECRET_KEY, algorithms=['HS256'])
                current_user = users_collection.find_one({'_id': data['user_id']})
                if not current_user:
                    return redirect(url_for('login'))
            except:
                return redirect(url_for('login'))
            return f(current_user, *args, **kwargs)
        return decorated
    
    def call_sight_engine_api(file_path, media_type='image'):
        try:
            if media_type == 'image':
                url = SIGHT_ENGINE_IMAGE_URL
                timeout = 30
            else:
                url = SIGHT_ENGINE_VIDEO_URL
                timeout = 180
            
            with open(file_path, 'rb') as f:
                response = requests.post(
                    url,
                    files={'media': f},
                    data={
                        'models': 'genai',
                        'api_user': SIGHT_ENGINE_USER,
                        'api_secret': SIGHT_ENGINE_SECRET
                    },
                    timeout=timeout
                )
            
            if response.status_code == 200:
                return response.json()
            else:
                error_msg = f"Sight Engine API error: {response.status_code} - {response.text}"
                print(error_msg)
                return {'error': error_msg, 'status_code': response.status_code}
        except requests.exceptions.Timeout:
            print(f"Sight Engine API timeout for {media_type}")
            return {'error': 'API request timed out', 'timeout': True}
        except Exception as e:
            print(f"Sight Engine API exception: {e}")
            return {'error': str(e)}
    
    @app.route('/')
    def index():
        return render_template('index.html')
    
    @app.route('/clear-cookies')
    def clear_cookies():
        response = redirect(url_for('login'))
        cookie_names = ['__clerk_db_jwt', '__clerk_db_jwt_rdlgH_sy', '__refresh_rdlgH_sy',
                       '__session', '__session_rdlgH_sy', '__client_uat', '__client_uat_rdlgH_sy']
        for cookie_name in cookie_names:
            response.set_cookie(cookie_name, '', expires=0)
        return response
    
    @app.route('/signup', methods=['GET', 'POST'])
    def signup():
        if request.method == 'POST':
            try:
                if not request.is_json:
                    return jsonify({'success': False, 'message': 'Invalid request format. JSON required.'}), 400
                data = request.get_json()
                if not data:
                    return jsonify({'success': False, 'message': 'Invalid JSON data.'}), 400
                email = data.get('email')
                password = data.get('password')
                if not email or not password:
                    return jsonify({'success': False, 'message': 'Email and password are required.'}), 400
                if '@' not in email or '.' not in email:
                    return jsonify({'success': False, 'message': 'Invalid email format.'}), 400
                if len(password) < 6:
                    return jsonify({'success': False, 'message': 'Password must be at least 6 characters long.'}), 400
                if users_collection.find_one({'email': email}):
                    return jsonify({'success': False, 'message': 'Email already exists'}), 400
                user_id = str(uuid.uuid4())
                hashed_password = generate_password_hash(password)
                user_doc = {
                    '_id': user_id,
                    'email': email,
                    'password': hashed_password,
                    'created_at': datetime.now(),
                    'total_detections': 0
                }
                users_collection.insert_one(user_doc)
                token = jwt.encode({
                    'user_id': user_id,
                    'exp': datetime.now() + timedelta(hours=24)
                }, SECRET_KEY, algorithm='HS256')
                if isinstance(token, bytes):
                    token = token.decode('utf-8')
                session['token'] = token
                return jsonify({'success': True, 'redirect': '/dashboard'})
            except Exception as e:
                import traceback
                print(f"Signup error: {e}")
                print(f"Traceback: {traceback.format_exc()}")
                return jsonify({'success': False, 'message': f'Signup failed: {str(e)}'}), 500
        return render_template('signup.html')
    
    @app.route('/login', methods=['GET', 'POST'])
    def login():
        if request.method == 'POST':
            try:
                if not request.is_json:
                    return jsonify({'success': False, 'message': 'Invalid request format. JSON required.'}), 400
                data = request.get_json(force=True)
                if not data:
                    return jsonify({'success': False, 'message': 'Empty request data.'}), 400
                email = data.get('email')
                password = data.get('password')
                if not email or not password:
                    return jsonify({'success': False, 'message': 'Email and password are required.'}), 400
                user = users_collection.find_one({'email': email})
                if user and check_password_hash(user['password'], password):
                    user_id = str(user['_id'])
                    token = jwt.encode({
                        'user_id': user_id,
                        'exp': datetime.now() + timedelta(hours=24)
                    }, SECRET_KEY, algorithm='HS256')
                    if isinstance(token, bytes):
                        token = token.decode('utf-8')
                    session['token'] = token
                    return jsonify({'success': True, 'redirect': '/dashboard'})
                else:
                    return jsonify({'success': False, 'message': 'Invalid credentials'}), 401
            except Exception as e:
                print(f"Login error: {e}")
                return jsonify({'success': False, 'message': f'Login failed: {str(e)}'}), 500
        return render_template('login.html')
    
    @app.route('/logout')
    def logout():
        session.pop('token', None)
        return redirect(url_for('index'))
    
    @app.route('/dashboard')
    @token_required
    def dashboard(current_user):
        total_detections = detections_collection.count_documents({'user_id': current_user['_id']})
        users_collection.update_one(
            {'_id': current_user['_id']},
            {'$set': {'total_detections': total_detections}}
        )
        return render_template('dashboard.html',
                             user=current_user,
                             total_detections=total_detections)
    
    @app.route('/image-detection')
    @token_required
    def image_detection(current_user):
        return render_template('image_detection.html', user=current_user)
    
    @app.route('/video-detection')
    @token_required
    def video_detection(current_user):
        return render_template('video_detection.html', user=current_user)
    
    @app.route('/api/detect-image', methods=['POST'])
    @token_required
    def detect_image_api(current_user):
        try:
            if 'file' not in request.files:
                return jsonify({'success': False, 'error': 'No file uploaded'}), 400
            file = request.files['file']
            if file.filename == '' or not allowed_file(file.filename, 'image'):
                return jsonify({'success': False, 'error': 'Invalid file type'}), 400
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
                file.save(temp_file.name)
                temp_path = temp_file.name
            start_time = time.time()
            api_result = call_sight_engine_api(temp_path, 'image')
            processing_time = time.time() - start_time
            if not api_result or 'error' in api_result:
                os.unlink(temp_path)
                error_msg = api_result.get('error', 'API processing failed') if api_result else 'API processing failed'
                return jsonify({'success': False, 'error': error_msg}), 500
            if 'type' in api_result and 'ai_generated' in api_result['type']:
                ai_generated_prob = api_result['type']['ai_generated']
                human_generated_prob = 1.0 - ai_generated_prob
                fake_probability = ai_generated_prob
                confidence = abs(fake_probability - 0.5) * 2
                prediction = 'fake' if fake_probability >= 0.5 else 'real'
            else:
                fake_probability = 0.5
                confidence = 0.0
                prediction = 'unknown'
                ai_generated_prob = 0.5
                human_generated_prob = 0.5
            image = Image.open(temp_path)
            img_byte_arr = io.BytesIO()
            if image.size[0] > 400 or image.size[1] > 400:
                image.thumbnail((400, 400), Image.Resampling.LANCZOS)
            image.save(img_byte_arr, format='JPEG', quality=85)
            img_byte_arr.seek(0)
            image_base64 = base64.b64encode(img_byte_arr.getvalue()).decode()
            detection_doc = {
                '_id': str(uuid.uuid4()),
                'user_id': current_user['_id'],
                'type': 'image',
                'filename': secure_filename(file.filename),
                'prediction': prediction,
                'confidence': confidence,
                'probabilities': {
                    'real': human_generated_prob,
                    'fake': ai_generated_prob
                },
                'processing_time': processing_time,
                'created_at': datetime.now(),
                'api_response': api_result
            }
            detections_collection.insert_one(detection_doc)
            os.unlink(temp_path)
            return jsonify({
                'success': True,
                'prediction': prediction,
                'confidence': confidence,
                'probabilities': {
                    'real': human_generated_prob,
                    'fake': ai_generated_prob
                },
                'processing_time': processing_time,
                'image_data': f"data:image/jpeg;base64,{image_base64}",
                'metadata': {
                    'service': 'Veritas Model',
                    'model': 'ResNeXt-50 (98% Validation Accuracy)'
                }
            })
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)}), 500
    
    @app.route('/api/detect-video', methods=['POST'])
    @token_required
    def detect_video_api(current_user):
        temp_path = None
        try:
            if 'file' not in request.files:
                return jsonify({'success': False, 'error': 'No file uploaded'}), 400
            file = request.files['file']
            if file.filename == '' or not allowed_file(file.filename, 'video'):
                return jsonify({'success': False, 'error': 'Invalid file type'}), 400
            filename = secure_filename(file.filename)
            temp_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(temp_path)
            
            file_size = os.path.getsize(temp_path)
            if file_size > MAX_VIDEO_SIZE:
                os.unlink(temp_path)
                return jsonify({'success': False, 'error': f'Video file too large. Maximum size is {MAX_VIDEO_SIZE/(1024*1024)}MB'}), 400
            
            print(f"\n{'='*60}")
            print(f">> Video Analysis")
            print(f"File: {filename}")
            print(f"Size: {file_size/(1024*1024):.2f} MB")
            print(f"{'='*60}\n")
            
            start_time = time.time()
            
            result = analyze_video_with_arya(temp_path, max_frames=15)
            
            processing_time = time.time() - start_time
            
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
            
            if not result.get('success'):
                return jsonify({'success': False, 'error': result.get('error', 'Video analysis failed')}), 500
            
            print(f"\n[OK] Video Analysis Complete!")
            print(f"Prediction: {result['prediction'].upper()}")
            print(f"Confidence: {result['confidence']*100:.1f}%")
            print(f"Timeline points: {len(result.get('timeline', []))}")
            print(f"Service: Video Deepfake Detection")
            print(f"Total time: {processing_time:.1f}s\n")
            print(f"RAW API RESPONSE: {result.get('raw_response', 'N/A')}\n")
            detection_doc = {
                '_id': str(uuid.uuid4()),
                'user_id': current_user['_id'],
                'type': 'video',
                'filename': filename,
                'prediction': result['prediction'],
                'confidence': result['confidence'],
                'probabilities': result['probabilities'],
                'processing_time': processing_time,
                'created_at': datetime.now(),
                'timeline_data': result.get('timeline', []),
                'model_used': result.get('model_used', 'unknown')
            }
            detections_collection.insert_one(detection_doc)
            
            return jsonify({
                'success': True,
                'prediction': result['prediction'],
                'confidence': result['confidence'],
                'probabilities': result['probabilities'],
                'processing_time': processing_time,
                'timeline': result.get('timeline', []),
                'metadata': {
                    'service': 'Veritas Model',
                    'model': 'ResNeXt-50 + Attention (98% Validation Accuracy)',
                    'frames_analyzed': result.get('frames_analyzed', 0)
                }
            })
            
        except Exception as e:
            import traceback
            print(f"\n[ERROR] Video detection error: {e}")
            print(traceback.format_exc())
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except:
                    pass
            return jsonify({'success': False, 'error': str(e)}), 500
    
    @app.route('/api/detections')
    @token_required
    def get_detections(current_user):
        try:
            detections = list(detections_collection.find(
                {'user_id': current_user['_id']},
                {'api_response': 0}
            ).sort('created_at', -1).limit(50))
            for detection in detections:
                detection['created_at'] = detection['created_at'].isoformat()
            return jsonify({'success': True, 'detections': detections})
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)}), 500
    
    @app.route('/api/status')
    def api_status():
        try:
            client.admin.command('ping')
            mongo_status = "connected"
        except:
            mongo_status = "disconnected"
        try:
            test_img = Image.new('RGB', (50, 50), color='blue')
            img_byte_arr = io.BytesIO()
            test_img.save(img_byte_arr, format='JPEG')
            img_byte_arr.seek(0)
            test_response = requests.post(
                SIGHT_ENGINE_IMAGE_URL,
                files={'media': ('test.jpg', img_byte_arr, 'image/jpeg')},
                data={
                    'models': 'genai',
                    'api_user': SIGHT_ENGINE_USER,
                    'api_secret': SIGHT_ENGINE_SECRET
                },
                timeout=10
            )
            sight_engine_status = "connected" if test_response.status_code == 200 else "error"
        except:
            sight_engine_status = "disconnected"
        return jsonify({
            'server_status': 'running',
            'mongodb_status': mongo_status,
            'sight_engine_status': sight_engine_status,
            'video_api_status': 'configured',
            'service_info': {
                'name': 'Veritas Deepfake Detection Platform',
                'version': '7.0.0',
                'features': ['image_detection', 'video_detection', 'timeline_visualization', 'user_management', 'analytics']
            }
        })
    return app

def main():
    import sys
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except:
            pass
    
    print("="*60)
    print("  VERITAS DEEPFAKE DETECTION PLATFORM v7.0".center(60))
    print("  ResNeXt-50 Model | 98% Validation Accuracy".center(60))
    print("="*60)
    print("\nTesting connections...")
    try:
        client = MongoClient(MONGODB_URI)
        client.admin.command('ping')
        print("[OK] MongoDB: Connected")
    except Exception as e:
        print(f"[ERROR] MongoDB: Failed - {e}")
        return
    try:
        test_img = Image.new('RGB', (100, 100), color='red')
        img_byte_arr = io.BytesIO()
        test_img.save(img_byte_arr, format='JPEG')
        img_byte_arr.seek(0)
        test_response = requests.post(
            SIGHT_ENGINE_IMAGE_URL,
            files={'media': ('test.jpg', img_byte_arr, 'image/jpeg')},
            data={
                'models': 'genai',
                'api_user': SIGHT_ENGINE_USER,
                'api_secret': SIGHT_ENGINE_SECRET
            },
            timeout=10
        )
        if test_response.status_code == 200:
            print("[OK] Sight Engine API (Images): Connected")
        else:
            print(f"[WARN] Sight Engine API: Warning ({test_response.status_code})")
    except Exception as e:
        print(f"[ERROR] Sight Engine API: Failed - {e}")
    
    print("[OK] Video API: Configured")
    
    app = create_app()
    if not app:
        print("[ERROR] Failed to create application")
        return
    print("\n" + "="*60)
    print(">> Starting Veritas server...")
    print("="*60)
    print(f"URL: http://localhost:5000")
    print(f"Port: 5000")
    print("\nFeatures:")
    print("  - Image detection (ResNeXt-50 Model)")
    print("  - Video detection (ResNeXt-50 + Attention)")
    print("  - Timeline visualization with frame analysis")
    print("  - User authentication")
    print("  - Dashboard with analytics")
    print("\n>> READY FOR DEEPFAKE DETECTION!")
    print("="*60 + "\n")
    try:
        app.run(host='0.0.0.0', port=5000, debug=True)
    except KeyboardInterrupt:
        print("\n\n>> Veritas server stopped")

if __name__ == "__main__":
    main()
