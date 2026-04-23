# app.py
import streamlit as st
import time
import pandas as pd
from datetime import datetime

# Import configuration
from config.settings import init_session_state, APP_TITLE, APP_VERSION, DEFAULT_PATIENT

# Import utilities
from utils.theme_manager import render_theme_toggle, get_theme_colors
from utils.file_handlers import process_uploaded_files, load_image, display_image_grid
from utils.data_manager import save_to_history, save_patient_data, generate_txt_report, generate_csv_data

# Import components
from components.sidebar import render_sidebar
from components.report_display import (
    render_report_header, render_patient_info_section, render_clinical_indication_section,
    render_modality_section, render_ai_model_section, render_brain_structures_section,
    render_lesion_detection_section, render_tumor_classification_section,
    render_performance_metrics_section, render_impression_section,
    render_recommendation_section, render_disclaimer, render_footer
)

# Import models
from models.brain_mri_analyzer import BrainMRIAnalyzer

# Import CSS
from assets.css.styles import get_css

# Page configuration
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
init_session_state()

# Render theme toggle
render_theme_toggle()

# Get theme colors
theme_colors = get_theme_colors()

# Apply CSS
st.markdown(get_css(
    theme_colors['bg'],
    theme_colors['text'],
    theme_colors['card'],
    theme_colors['border']
), unsafe_allow_html=True)

# Render header
render_report_header()

# Render sidebar - now returns selected, uploaded_files, patient_info, and upload_method
selected, uploaded_files, patient_info, upload_method = render_sidebar()

# Main content area
st.markdown("---")

if uploaded_files is not None:
    # Process uploaded files based on upload method
    processed_files = process_uploaded_files(uploaded_files, upload_method)
    
    if processed_files and len(processed_files) > 0:
        # Display uploaded images in a grid
        st.markdown("### 🖼️ Uploaded Images")
        display_image_grid(processed_files)
        
        # Analyze button with animation
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🔬 Generate AI Reports", type="primary", use_container_width=True):
                
                # Progress bar animation
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Initialize analyzer
                with st.spinner("Initializing AI models..."):
                    analyzer = BrainMRIAnalyzer()
                
                all_reports = []
                
                for idx, uploaded_file in enumerate(processed_files):
                    # Update progress
                    progress = (idx + 1) / len(processed_files)
                    progress_bar.progress(progress)
                    status_text.text(f"Processing image {idx + 1} of {len(processed_files)}...")
                    
                    # Load image
                    image = load_image(uploaded_file)
                    if image and image.mode != 'L':
                        image = image.convert('L')
                    
                    if image:
                        # Generate report
                        with st.spinner(f"Analyzing image {idx + 1}..."):
                            report = analyzer.analyze_brain_mri(image)
                            all_reports.append(report)
                            
                            # Save to history
                            patient_name = patient_info.get('patient_name', f"Patient_{idx+1}") if patient_info else f"Patient_{idx+1}"
                            findings = 'Tumor detected' if report['lesions'] else 'Normal'
                            confidence = report['lesions'][0]['confidence'] if report['lesions'] else 0.95
                            
                            save_to_history(report, patient_name, findings, confidence)
                    else:
                        st.error(f"Failed to load image {idx + 1}")
                
                status_text.text("✅ All images processed!")
                time.sleep(1)
                status_text.empty()
                progress_bar.empty()
                
                # Store reports in session state
                st.session_state.all_reports = all_reports
                st.session_state.reports_generated = True
                
                # Success animation
                st.markdown("""
                    <div class="success-message" style="text-align: center;">
                        ✅ Analysis Complete! All reports generated successfully.
                    </div>
                """, unsafe_allow_html=True)
                
                # Force a rerun to display reports
                st.rerun()
    
    else:
        st.warning("No valid images found in the uploaded files. Please check your files and try again.")

# Display reports if they exist in session state
if st.session_state.get('reports_generated', False) and st.session_state.get('all_reports'):
    for report_idx, report in enumerate(st.session_state.all_reports):
        st.markdown(f"## 📋 Report {report_idx + 1} of {len(st.session_state.all_reports)}")
        
        # Use patient info from session or defaults
        current_patient = patient_info if patient_info else DEFAULT_PATIENT
        
        # Render all report sections
        render_patient_info_section(current_patient)
        render_clinical_indication_section(
            current_patient.get('clinical_indication', '') if current_patient else ''
        )
        render_modality_section(report)
        render_ai_model_section(report)
        render_brain_structures_section(report)
        render_lesion_detection_section(report)
        render_tumor_classification_section(report)
        render_performance_metrics_section(report)
        render_impression_section(report)
        render_recommendation_section(report)
        render_disclaimer()
        
        st.markdown("---")
    
    # Download options
    st.markdown("### 📥 Download Options")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Generate TXT report
        txt_content = generate_txt_report(st.session_state.all_reports)
        st.download_button(
            label="📄 Download TXT",
            data=txt_content,
            file_name=f"MRI_Reports_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True
        )
    
    with col2:
        # Generate CSV data
        df = generate_csv_data(st.session_state.all_reports)
        st.download_button(
            label="📊 Download CSV",
            data=df.to_csv(index=False),
            file_name=f"MRI_Data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col3:
        # Save patient data if auto-save is enabled
        if st.session_state.auto_save and patient_info:
            findings = 'Abnormal' if st.session_state.all_reports[0]['lesions'] else 'Normal'
            save_patient_data(patient_info, findings)
            
            # Convert patient data to DataFrame for download
            if st.session_state.patient_data:
                df_patients = pd.DataFrame(st.session_state.patient_data)
                st.download_button(
                    label="📥 Download Patient Database",
                    data=df_patients.to_csv(index=False),
                    file_name=f"Patient_Database_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

else:
    # Welcome message when no files are uploaded
    st.markdown("""
        <div class="info-box" style="text-align: center; padding: 3rem;">
            <h2>👋 Welcome to AI-Assisted MRI Analysis</h2>
            <p style="font-size: 1.2rem;">Please upload images using the control panel on the left</p>
            <div class="loading-spinner"></div>
        </div>
    """, unsafe_allow_html=True)

# Render footer
render_footer()

# Add a clear button in the main area
if st.session_state.get('reports_generated', False):
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔄 Clear All Reports", use_container_width=True):
            st.session_state.reports_generated = False
            st.session_state.all_reports = []
            st.rerun()