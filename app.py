import streamlit as st
import cv2
import numpy as np
import pandas as pd
import time
import threading
from collections import deque, Counter
import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import base64
import os
from queue import Queue, Empty
import json
import tempfile

# Try to import YOLO
try:
    from ultralytics import YOLO
    import torch
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    st.error("YOLOv8 not available. Please install: pip install ultralytics torch")

# Try pygame for sound
try:
    import pygame
    pygame.mixer.init()
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="Pro Smoke Detection System",
    page_icon="🚭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful UI
def inject_custom_css():
    st.markdown("""
        <style>
            /* Import modern fonts */
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
            
            /* Global styles */
            .main .block-container {
                padding-top: 1rem;
                padding-bottom: 2rem;
                font-family: 'Inter', sans-serif;
            }
            
            /* Header styling */
            .main-header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 2rem;
                border-radius: 15px;
                margin-bottom: 2rem;
                text-align: center;
                box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            }
            
            .main-header h1 {
                margin: 0;
                font-size: 2.5rem;
                font-weight: 700;
            }
            
            .main-header p {
                margin: 0.5rem 0 0 0;
                opacity: 0.9;
                font-size: 1.1rem;
            }
            
            /* Metrics styling */
            div[data-testid="metric-container"] {
                background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
                border: none;
                padding: 1.5rem;
                border-radius: 12px;
                color: white;
                box-shadow: 0 8px 25px rgba(0,0,0,0.15);
                transition: transform 0.2s ease;
            }
            
            div[data-testid="metric-container"]:hover {
                transform: translateY(-2px);
                box-shadow: 0 12px 35px rgba(0,0,0,0.2);
            }
            
            div[data-testid="metric-container"] > div:first-child {
                color: rgba(255,255,255,0.8);
                font-weight: 500;
            }
            
            div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
                color: #ffffff;
                font-size: 2.5rem;
                font-weight: 700;
            }
            
            /* Sidebar styling */
            .sidebar .block-container {
                background: linear-gradient(180deg, #2c3e50 0%, #34495e 100%);
                border-radius: 0;
            }
            
            /* Button styling */
            .stButton > button {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                border-radius: 10px;
                padding: 0.6rem 2rem;
                font-weight: 600;
                transition: all 0.3s ease;
                box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
            }
            
            .stButton > button:hover {
                transform: translateY(-2px);
                box-shadow: 0 8px 25px rgba(102, 126, 234, 0.6);
            }
            
            .stButton > button:disabled {
                background: #95a5a6;
                transform: none;
                box-shadow: none;
            }
            
            /* Alert styling */
            .alert-box {
                background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
                color: white;
                padding: 1rem;
                border-radius: 10px;
                margin: 1rem 0;
                animation: pulse 1s infinite;
            }
            
            @keyframes pulse {
                0% { opacity: 1; }
                50% { opacity: 0.7; }
                100% { opacity: 1; }
            }
            
            /* Video container styling */
            .video-container {
                border-radius: 15px;
                overflow: hidden;
                box-shadow: 0 10px 30px rgba(0,0,0,0.3);
                background: #000;
            }
            
            /* Tab styling */
            .stTabs [data-baseweb="tab-list"] {
                gap: 8px;
            }
            
            .stTabs [data-baseweb="tab"] {
                border-radius: 10px;
                padding: 0.5rem 1rem;
                background: rgba(102, 126, 234, 0.1);
                border: 1px solid rgba(102, 126, 234, 0.3);
            }
            
            .stTabs [aria-selected="true"] {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
            }
            
            /* Status indicators */
            .status-indicator {
                display: inline-block;
                width: 12px;
                height: 12px;
                border-radius: 50%;
                margin-right: 8px;
            }
            
            .status-active {
                background: #2ecc71;
                animation: pulse 1s infinite;
            }
            
            .status-inactive {
                background: #95a5a6;
            }
            
            .status-alert {
                background: #e74c3c;
                animation: pulse 0.5s infinite;
            }
        </style>
    """, unsafe_allow_html=True)

# Initialize session state
def initialize_session_state():
    defaults = {
        'camera_active': False,
        'detection_model': None,
        'confidence_threshold': 0.5,
        'enable_alerts': True,
        'alert_sound': True,
        'detection_history': deque(maxlen=1000),
        'fps_history': deque(maxlen=30),
        'total_detections': 0,
        'smoking_detections': 0,
        'cigarette_detections': 0,
        'last_alert_time': 0,
        'alert_cooldown': 3.0,
        'current_frame': None,
        'detection_data': pd.DataFrame(),
        'system_status': 'Idle',
        'camera_thread': None,
        'processed_image': None,
        'image_detections': [],
        'processed_video_path': None,
        'video_detections': []
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

# Load detection model
@st.cache_resource
def load_detection_model():
    if not YOLO_AVAILABLE:
        return None
    
    try:
        # Try different model options
        model_options = [
            "best.pt",     # Custom trained model for smoking
            "yolov8n.pt",  # Nano model for speed
            "yolov8s.pt",  # Small model
            "yolov8m.pt"   # Medium model
        ]
        
        for model_path in model_options:
            if os.path.exists(model_path):
                model = YOLO(model_path)
                st.success(f"✅ Model loaded: {model_path}")
                return model
        
        # Default to nano model if no custom model found
        model = YOLO("yolov8n.pt")
        st.info("📦 Using default YOLOv8 nano model")
        return model
        
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None

# Enhanced smoking detection with better visualization
def detect_smoking_activity(frame, model, confidence_threshold):
    if model is None:
        return frame, []
    
    try:
        # Run inference
        results = model(frame, conf=confidence_threshold, verbose=False)
        
        detections = []
        annotated_frame = frame.copy()
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                
                if hasattr(model, 'names'):
                    class_name = model.names[class_id]
                else:
                    class_name = f"Object_{class_id}"
                
                # Enhanced detection logic
                is_smoking_related = False
                detection_type = "unknown"
                label_text = class_name
                color = (0, 255, 0)  # Default green
                
                # Check for smoking-related classes
                smoking_keywords = ['smoke', 'smoking', 'cigarette', 'cigar', 'person']
                
                if 'person' in class_name.lower():
                    # For person detection, we'll check context or use additional logic
                    # For now, classify all persons as potentially smoking for demo
                    detection_type = "person"
                    label_text = "PERSON"
                    color = (0, 255, 255)  # Yellow for person
                    
                elif any(keyword in class_name.lower() for keyword in ['smoke', 'smoking']):
                    is_smoking_related = True
                    detection_type = "smoking"
                    label_text = "SMOKING"
                    color = (0, 0, 255)  # Red for smoking
                    
                elif any(keyword in class_name.lower() for keyword in ['cigarette', 'cigar']):
                    is_smoking_related = True
                    detection_type = "cigarette"
                    label_text = "CIGARETTE"
                    color = (255, 0, 0)  # Blue for cigarette
                
                # Draw bounding box with enhanced visibility
                thickness = 3
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
                
                # Prepare enhanced label with confidence
                confidence_text = f"{label_text} ({confidence:.2f})"
                
                # Calculate text size for background
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.7
                text_thickness = 2
                (text_width, text_height), baseline = cv2.getTextSize(
                    confidence_text, font, font_scale, text_thickness
                )
                
                # Draw label background with padding
                padding = 8
                bg_x1 = x1
                bg_y1 = y1 - text_height - padding * 2
                bg_x2 = x1 + text_width + padding * 2
                bg_y2 = y1
                
                # Ensure background doesn't go outside frame
                bg_y1 = max(bg_y1, 0)
                
                # Draw background rectangle
                cv2.rectangle(annotated_frame, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
                
                # Draw text
                text_x = x1 + padding
                text_y = y1 - padding
                cv2.putText(annotated_frame, confidence_text, (text_x, text_y), 
                           font, font_scale, (255, 255, 255), text_thickness)
                
                # Add detection to list
                detections.append({
                    'label': label_text,
                    'confidence': confidence,
                    'bbox': (x1, y1, x2, y2),
                    'type': detection_type,
                    'timestamp': datetime.datetime.now(),
                    'class_name': class_name
                })
        
        return annotated_frame, detections
        
    except Exception as e:
        st.error(f"Detection error: {e}")
        return frame, []

# Improved Camera Thread with better management
class CameraThread(threading.Thread):
    def __init__(self, camera_index=0):
        super().__init__(daemon=True)
        self.camera_index = camera_index
        self.cap = None
        self.running = False
        self.frame_queue = Queue(maxsize=2)
        self.is_opened = False
        
    def start_capture(self):
        # Release any existing capture
        self.stop_capture()
        
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            return False
            
        # Optimized settings for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # Test if camera is working
        ret, _ = self.cap.read()
        if not ret:
            self.cap.release()
            return False
        
        self.is_opened = True
        self.running = True
        self.start()
        return True
        
    def run(self):
        while self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # Clear old frames and add new one
                while not self.frame_queue.empty():
                    try:
                        self.frame_queue.get_nowait()
                    except:
                        pass
                try:
                    self.frame_queue.put_nowait(frame)
                except:
                    pass
            else:
                break
                
    def get_frame(self):
        try:
            return self.frame_queue.get_nowait()
        except:
            return None
            
    def stop_capture(self):
        self.running = False
        self.is_opened = False
        if self.cap:
            self.cap.release()
            self.cap = None

# Alert system
def trigger_alert(detection_type):
    current_time = time.time()
    if current_time - st.session_state.last_alert_time < st.session_state.alert_cooldown:
        return
    
    st.session_state.last_alert_time = current_time
    
    if detection_type == "smoking":
        st.toast("🚭 SMOKING ACTIVITY DETECTED!", icon="🚨")
        alert_message = "🚭 SMOKING ACTIVITY DETECTED!"
    elif detection_type == "cigarette":
        st.toast("🚬 CIGARETTE DETECTED!", icon="⚠️")
        alert_message = "🚬 CIGARETTE DETECTED!"
    
    # Play sound if available
    if st.session_state.alert_sound and PYGAME_AVAILABLE:
        try:
            # Simple beep sound generation would go here
            pass
        except:
            pass

# Process uploaded image
def process_uploaded_image(uploaded_file, model, confidence_threshold):
    try:
        # Read image file
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if image is None:
            st.error("❌ Failed to decode image. Please try a different format.")
            return None, []
        
        # Perform detection
        annotated_image, detections = detect_smoking_activity(image, model, confidence_threshold)
        
        return annotated_image, detections
        
    except Exception as e:
        st.error(f"❌ Error processing image: {e}")
        return None, []

# Process uploaded video
def process_uploaded_video(uploaded_file, model, confidence_threshold):
    try:
        # Save uploaded video to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            temp_video_path = tmp_file.name
        
        # Open video
        cap = cv2.VideoCapture(temp_video_path)
        if not cap.isOpened():
            os.unlink(temp_video_path)
            st.error("❌ Failed to open video file.")
            return None, []
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create output video
        output_path = tempfile.mktemp(suffix='_processed.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process video frames
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        frame_count = 0
        all_detections = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            annotated_frame, detections = detect_smoking_activity(frame, model, confidence_threshold)
            
            # Add frame info to detections
            for detection in detections:
                detection['frame_number'] = frame_count
                detection['timestamp_video'] = frame_count / fps
                all_detections.append(detection)
            
            # Write processed frame
            out.write(annotated_frame)
            
            frame_count += 1
            progress = frame_count / total_frames
            progress_bar.progress(progress)
            status_text.text(f"Processing frame {frame_count}/{total_frames}")
        
        # Cleanup
        cap.release()
        out.release()
        os.unlink(temp_video_path)
        
        progress_bar.empty()
        status_text.empty()
        
        return output_path, all_detections
        
    except Exception as e:
        st.error(f"❌ Error processing video: {e}")
        return None, []

# Main application
def main():
    inject_custom_css()
    initialize_session_state()
    
    # Header
    st.markdown("""
        <div class="main-header">
            <h1>🚭 Pro Smoke Detection System</h1>
            <p>AI-Powered Real-time Smoking Detection with Advanced Analytics</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Load model
    if st.session_state.detection_model is None:
        with st.spinner("🤖 Loading AI Detection Model..."):
            st.session_state.detection_model = load_detection_model()
    
    # Sidebar controls
    with st.sidebar:
        st.markdown("### 🎛️ System Controls")
        
        # Status indicator
        status = st.session_state.system_status
        status_color = {
            'Idle': 'status-inactive',
            'Active': 'status-active',
            'Alert': 'status-alert'
        }.get(status, 'status-inactive')
        
        st.markdown(f"""
            <div>
                <span class="status-indicator {status_color}"></span>
                <strong>Status:</strong> {status}
            </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Input mode selection
        st.markdown("### 📱 Input Source")
        input_mode = st.radio(
            "Select Input Mode",
            ["📹 Live Camera", "🖼️ Upload Image", "🎬 Upload Video"]
        )
        
        # Camera controls
        if input_mode == "📹 Live Camera":
            camera_index = st.selectbox("📹 Camera Source", [0, 1, 2])
            
            col1, col2 = st.columns(2)
            with col1:
                start_btn = st.button("🎥 Start", use_container_width=True, key="start_camera")
            with col2:
                stop_btn = st.button("⏹️ Stop", use_container_width=True, key="stop_camera")
        
        st.divider()
        
        # Detection settings
        st.markdown("### ⚙️ Detection Settings")
        confidence = st.slider(
            "🎯 Confidence Threshold",
            min_value=0.1, max_value=0.9, value=0.5, step=0.05
        )
        st.session_state.confidence_threshold = confidence
        
        enable_alerts = st.checkbox("🚨 Enable Alerts", value=True)
        st.session_state.enable_alerts = enable_alerts
        
        if enable_alerts:
            alert_sound = st.checkbox("🔊 Alert Sound", value=True)
            st.session_state.alert_sound = alert_sound
        
        st.divider()
        
        # Reset button
        if st.button("🔄 Reset All Data", type="secondary"):
            for key in ['detection_history', 'total_detections', 'smoking_detections', 'cigarette_detections']:
                if key in st.session_state:
                    if key == 'detection_history':
                        st.session_state[key] = deque(maxlen=1000)
                    else:
                        st.session_state[key] = 0
            st.success("Data reset successfully!")
    
    # Handle camera controls
    if input_mode == "📹 Live Camera":
        if 'start_btn' in locals() and start_btn and not st.session_state.camera_active:
            # Stop any existing camera
            if st.session_state.camera_thread:
                st.session_state.camera_thread.stop_capture()
            
            # Start new camera
            st.session_state.camera_thread = CameraThread(camera_index)
            if st.session_state.camera_thread.start_capture():
                st.session_state.camera_active = True
                st.session_state.system_status = 'Active'
                st.success("📹 Camera started successfully!")
            else:
                st.error("❌ Failed to start camera. Check connection and permissions.")
                st.session_state.camera_active = False
        
        if 'stop_btn' in locals() and stop_btn and st.session_state.camera_active:
            if st.session_state.camera_thread:
                st.session_state.camera_thread.stop_capture()
            st.session_state.camera_active = False
            st.session_state.system_status = 'Idle'
            st.info("📹 Camera stopped.")
    
    # Main content area
    tab1, tab2, tab3 = st.tabs(["📹 Detection", "📊 Analytics", "📋 Logs"])
    
    with tab1:
        if input_mode == "📹 Live Camera":
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.markdown("### 🔴 Live Camera Feed")
                video_placeholder = st.empty()
                
                if st.session_state.camera_active and st.session_state.camera_thread:
                    frame = st.session_state.camera_thread.get_frame()
                    if frame is not None:
                        # Perform detection
                        start_time = time.time()
                        annotated_frame, detections = detect_smoking_activity(
                            frame, st.session_state.detection_model, st.session_state.confidence_threshold
                        )
                        
                        # Calculate and display FPS
                        fps = 1.0 / (time.time() - start_time) if time.time() - start_time > 0 else 0
                        st.session_state.fps_history.append(fps)
                        avg_fps = sum(st.session_state.fps_history) / len(st.session_state.fps_history)
                        
                        cv2.putText(annotated_frame, f"FPS: {avg_fps:.1f}", (10, 30), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        
                        # Display frame
                        video_placeholder.image(
                            cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                            channels="RGB", use_container_width=True
                        )
                        
                        # Process detections
                        for detection in detections:
                            st.session_state.detection_history.append(detection)
                            st.session_state.total_detections += 1
                            
                            if detection['type'] in ['smoking', 'cigarette']:
                                if detection['type'] == 'smoking':
                                    st.session_state.smoking_detections += 1
                                else:
                                    st.session_state.cigarette_detections += 1
                                
                                if st.session_state.enable_alerts:
                                    trigger_alert(detection['type'])
                                    st.session_state.system_status = 'Alert'
                    else:
                        # Show "no signal" placeholder
                        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(placeholder, "No Camera Signal", (180, 240), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                        video_placeholder.image(placeholder)
                else:
                    # Show "camera inactive" placeholder
                    placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(placeholder, "Camera Inactive", (200, 240), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    video_placeholder.image(placeholder)
            
            with col2:
                st.markdown("### 📊 Live Stats")
                if st.session_state.fps_history:
                    avg_fps = sum(st.session_state.fps_history) / len(st.session_state.fps_history)
                    st.metric("🚀 FPS", f"{avg_fps:.1f}")
                
                st.metric("🔍 Total", st.session_state.total_detections)
                st.metric("🚭 Smoking", st.session_state.smoking_detections)
                st.metric("🚬 Cigarette", st.session_state.cigarette_detections)
        
        elif input_mode == "🖼️ Upload Image":
            st.markdown("### 🖼️ Image Analysis")
            
            uploaded_image = st.file_uploader(
                "Choose an image file", 
                type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
                key="image_uploader"
            )
            
            if uploaded_image is not None:
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown("#### Original Image")
                    # Display original image
                    st.image(uploaded_image, use_container_width=True)
                
                with col2:
                    if st.button("🔍 Analyze Image", type="primary"):
                        with st.spinner("Analyzing image..."):
                            annotated_image, detections = process_uploaded_image(
                                uploaded_image, st.session_state.detection_model, st.session_state.confidence_threshold
                            )
                            
                            if annotated_image is not None:
                                st.session_state.processed_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
                                st.session_state.image_detections = detections
                                
                                # Update counters
                                for detection in detections:
                                    st.session_state.detection_history.append(detection)
                                    st.session_state.total_detections += 1
                                    
                                    if detection['type'] == 'smoking':
                                        st.session_state.smoking_detections += 1
                                    elif detection['type'] == 'cigarette':
                                        st.session_state.cigarette_detections += 1
                
                # Show results if available
                if 'processed_image' in st.session_state and st.session_state.processed_image is not None:
                    st.markdown("#### Detection Results")
                    st.image(st.session_state.processed_image, use_container_width=True, 
                            caption=f"Detected {len(st.session_state.image_detections)} objects")
                    
                    # Show detection details
                    if st.session_state.image_detections:
                        st.markdown("#### Detection Details:")
                        for i, detection in enumerate(st.session_state.image_detections):
                            with st.expander(f"Detection {i+1}: {detection['label']}"):
                                st.write(f"**Confidence:** {detection['confidence']:.3f}")
                                st.write(f"**Type:** {detection['type']}")
                                st.write(f"**Bounding Box:** {detection['bbox']}")
        
        elif input_mode == "🎬 Upload Video":
            st.markdown("### 🎬 Video Analysis")
            
            uploaded_video = st.file_uploader(
                "Choose a video file",
                type=['mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'],
                key="video_uploader"
            )
            
            if uploaded_video is not None:
                if st.button("🔍 Process Video", type="primary"):
                    with st.spinner("Processing video... This may take a while."):
                        output_path, detections = process_uploaded_video(
                            uploaded_video, st.session_state.detection_model, st.session_state.confidence_threshold
                        )
                        
                        if output_path and detections:
                            st.session_state.processed_video_path = output_path
                            st.session_state.video_detections = detections
                            
                            # Update counters
                            for detection in detections:
                                st.session_state.detection_history.append(detection)
                                st.session_state.total_detections += 1
                                
                                if detection['type'] == 'smoking':
                                    st.session_state.smoking_detections += 1
                                elif detection['type'] == 'cigarette':
                                    st.session_state.cigarette_detections += 1
                            
                            st.success(f"✅ Video processed! Found {len(detections)} total detections.")
                
                # Show processed video if available
                if 'processed_video_path' in st.session_state and st.session_state.processed_video_path:
                    if os.path.exists(st.session_state.processed_video_path):
                        st.markdown("#### 🎬 Processed Video with Detections")
                        
                        # Display the processed video
                        with open(st.session_state.processed_video_path, 'rb') as video_file:
                            video_bytes = video_file.read()
                        st.video(video_bytes)
                        
                        # Video analysis summary
                        if st.session_state.video_detections:
                            col1, col2, col3, col4 = st.columns(4)
                            
                            total_detections = len(st.session_state.video_detections)
                            smoking_count = len([d for d in st.session_state.video_detections if d['type'] == 'smoking'])
                            cigarette_count = len([d for d in st.session_state.video_detections if d['type'] == 'cigarette'])
                            person_count = len([d for d in st.session_state.video_detections if d['type'] == 'person'])
                            
                            with col1:
                                st.metric("📊 Total Detections", total_detections)
                            with col2:
                                st.metric("🚭 Smoking", smoking_count)
                            with col3:
                                st.metric("🚬 Cigarettes", cigarette_count)
                            with col4:
                                st.metric("👥 Persons", person_count)
                            
                            # Timeline chart for video detections
                            if len(st.session_state.video_detections) > 0:
                                st.markdown("#### 📈 Detection Timeline")
                                
                                # Create timeline data
                                timeline_data = []
                                for detection in st.session_state.video_detections:
                                    timeline_data.append({
                                        'time': detection.get('timestamp_video', 0),
                                        'type': detection['type'],
                                        'confidence': detection['confidence'],
                                        'frame': detection.get('frame_number', 0)
                                    })
                                
                                if timeline_data:
                                    df_timeline = pd.DataFrame(timeline_data)
                                    
                                    # Color mapping
                                    color_map = {
                                        'smoking': 'red',
                                        'cigarette': 'orange', 
                                        'person': 'blue'
                                    }
                                    
                                    fig = px.scatter(
                                        df_timeline,
                                        x='time',
                                        y='confidence',
                                        color='type',
                                        color_discrete_map=color_map,
                                        title="Detections Over Time",
                                        labels={'time': 'Time (seconds)', 'confidence': 'Confidence'},
                                        hover_data=['frame']
                                    )
                                    st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.markdown("### 📊 Detection Analytics")
        
        if st.session_state.detection_history:
            # Create analytics dataframe
            analytics_data = []
            for detection in st.session_state.detection_history:
                analytics_data.append({
                    'timestamp': detection.get('timestamp', datetime.datetime.now()),
                    'type': detection['type'],
                    'confidence': detection['confidence'],
                    'label': detection['label']
                })
            
            if analytics_data:
                df_analytics = pd.DataFrame(analytics_data)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Detection type distribution
                    type_counts = df_analytics['type'].value_counts()
                    fig_pie = px.pie(
                        values=type_counts.values,
                        names=type_counts.index,
                        title="Detection Types Distribution",
                        color_discrete_map={
                            'smoking': 'red',
                            'cigarette': 'orange',
                            'person': 'blue'
                        }
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                with col2:
                    # Confidence distribution
                    fig_hist = px.histogram(
                        df_analytics,
                        x='confidence',
                        color='type',
                        title="Confidence Score Distribution",
                        nbins=20
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)
                
                # Hourly detection pattern
                if 'timestamp' in df_analytics.columns:
                    df_analytics['hour'] = df_analytics['timestamp'].dt.hour
                    hourly_data = df_analytics.groupby(['hour', 'type']).size().reset_index(name='count')
                    
                    if not hourly_data.empty:
                        fig_hourly = px.bar(
                            hourly_data,
                            x='hour',
                            y='count',
                            color='type',
                            title="Detections by Hour of Day",
                            labels={'hour': 'Hour', 'count': 'Number of Detections'}
                        )
                        st.plotly_chart(fig_hourly, use_container_width=True)
                
                # Recent detections timeline
                st.markdown("### 📈 Recent Activity Timeline")
                recent_data = df_analytics.tail(50)  # Last 50 detections
                
                if not recent_data.empty and 'timestamp' in recent_data.columns:
                    fig_recent = px.scatter(
                        recent_data,
                        x='timestamp',
                        y='confidence',
                        color='type',
                        size='confidence',
                        title="Recent Detection Activity",
                        hover_data=['label']
                    )
                    st.plotly_chart(fig_recent, use_container_width=True)
        else:
            st.info("📊 No detection data available. Start detecting to see analytics!")
    
    with tab3:
        st.markdown("### 📋 Detection Logs")
        
        if st.session_state.detection_history:
            # Create detailed log
            log_data = []
            for i, detection in enumerate(reversed(list(st.session_state.detection_history))):
                log_data.append({
                    'ID': len(st.session_state.detection_history) - i,
                    'Timestamp': detection.get('timestamp', datetime.datetime.now()).strftime('%Y-%m-%d %H:%M:%S'),
                    'Type': detection['type'].title(),
                    'Label': detection['label'],
                    'Confidence': f"{detection['confidence']:.3f}",
                    'BBox': str(detection['bbox']),
                    'Class': detection.get('class_name', 'Unknown')
                })
            
            log_df = pd.DataFrame(log_data)
            
            # Filters
            col1, col2, col3 = st.columns(3)
            
            with col1:
                type_filter = st.multiselect(
                    "Filter by Type",
                    options=log_df['Type'].unique() if not log_df.empty else [],
                    default=log_df['Type'].unique() if not log_df.empty else []
                )
            
            with col2:
                min_confidence = st.slider("Min Confidence", 0.0, 1.0, 0.0, 0.1)
            
            with col3:
                max_entries = st.number_input("Max Entries", 10, 1000, 100)
            
            # Apply filters
            if not log_df.empty:
                filtered_df = log_df[
                    (log_df['Type'].isin(type_filter)) &
                    (log_df['Confidence'].astype(float) >= min_confidence)
                ].head(max_entries)
                
                # Display table
                st.dataframe(filtered_df, use_container_width=True, height=400)
                
                # Export button
                if st.button("📥 Export Detection Log"):
                    csv = filtered_df.to_csv(index=False)
                    b64 = base64.b64encode(csv.encode()).decode()
                    href = f'<a href="data:file/csv;base64,{b64}" download="detection_log_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.csv">Download CSV File</a>'
                    st.markdown(href, unsafe_allow_html=True)
                    st.success("Click the link above to download the log file!")
            else:
                st.info("No detection logs available yet.")
        else:
            st.info("📋 No logs available. Start detecting to generate logs!")
    
    # Auto-refresh for live camera
    if input_mode == "📹 Live Camera" and st.session_state.camera_active:
        time.sleep(0.05)  # Small delay for smooth updates
        st.rerun()

if __name__ == "__main__":
    main()