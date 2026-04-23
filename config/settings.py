# config/settings.py
import streamlit as st
from datetime import datetime

# Initialize session state
def init_session_state():
    """Initialize all session state variables"""
    if 'theme' not in st.session_state:
        st.session_state.theme = 'light'
    if 'report_history' not in st.session_state:
        st.session_state.report_history = []
    if 'patient_data' not in st.session_state:
        st.session_state.patient_data = []
    if 'confidence_threshold' not in st.session_state:
        st.session_state.confidence_threshold = 0.65
    if 'num_beams' not in st.session_state:
        st.session_state.num_beams = 5
    if 'temperature' not in st.session_state:
        st.session_state.temperature = 0.8
    if 'auto_save' not in st.session_state:
        st.session_state.auto_save = True
    if 'reports_generated' not in st.session_state:
        st.session_state.reports_generated = False
    if 'all_reports' not in st.session_state:
        st.session_state.all_reports = []
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = None
    if 'upload_method' not in st.session_state:
        st.session_state.upload_method = "Single Image"


# Application constants
APP_TITLE = "🧠 AI-Assisted MRI Brain Analysis Report"
APP_VERSION = "5.0"
APP_YEAR = "2026"

# Model configurations
MODEL_CONFIG = {
    'blip_model': "Salesforce/blip-image-captioning-base",
    'vit_model': "google/vit-base-patch16-224",
    'clip_model': "openai/clip-vit-base-patch32"
}

# Default patient info
DEFAULT_PATIENT = {
    'patient_id': 'MR00000',
    'patient_name': 'Not Provided',
    'age': 50,
    'gender': 'Not Specified',
    'study_date': datetime.now(),
    'physician': 'Dr. AI Assistant',
    'institution': 'AI Medical Center',
    'clinical_indication': 'Routine screening'
}