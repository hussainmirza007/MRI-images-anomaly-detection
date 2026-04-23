# components/sidebar.py
import streamlit as st
from streamlit_option_menu import option_menu
from datetime import datetime

def render_sidebar():
    """Render the sidebar with all controls"""
    with st.sidebar:
        st.markdown("## ⚙️ Control Panel")
        
        # Navigation menu
        selected = option_menu(
            menu_title=None,
            options=["Upload", "Parameters", "Patient Info", "History", "Settings"],
            icons=["cloud-upload", "sliders", "person", "clock-history", "gear"],
            menu_icon="cast",
            default_index=0,
            orientation="vertical"
        )

        
        patient_info = {}
        
        # Call the appropriate section based on selection
        if selected == "Upload":
            # Files are returned from the uploader and stored in session state for persistence
            uploaded_files, _ = render_upload_section()
            st.session_state.uploaded_files = uploaded_files
        
        elif selected == "Parameters":
            render_parameters_section()
        
        elif selected == "Patient Info":
            patient_info = render_patient_info_section()
        
        elif selected == "History":
            render_history_section()
        
        elif selected == "Settings":
            render_settings_section()
        
        # Return values (retrieved from session state where appropriate)
        return selected, st.session_state.get('uploaded_files'), patient_info, st.session_state.get('upload_method', 'Single Image')




def render_upload_section():
    """Render upload section"""
    st.markdown("### 📤 Upload Options")
    
    upload_method = st.radio(
        "Select upload method",
        ["Single Image", "Multiple Images", "ZIP Archive"],
        key="upload_method"
    )
    
    uploaded_files = None
    
    if upload_method == "Single Image":
        uploaded_file = st.file_uploader(
            "Upload MRI Image",
            type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
            accept_multiple_files=False,
            help="Upload a single brain MRI for analysis",
            key="single_uploader"
        )
        uploaded_files = uploaded_file
        
    elif upload_method == "Multiple Images":
        uploaded_files = st.file_uploader(
            "Upload MRI Images",
            type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
            accept_multiple_files=True,
            help="Upload multiple brain MRI images for batch analysis",
            key="multi_uploader"
        )
        
    else:  # ZIP Archive
        uploaded_files = st.file_uploader(
            "Upload ZIP Archive",
            type=['zip'],
            help="Upload a ZIP file containing multiple MRI images",
            key="zip_uploader"
        )
    
    return uploaded_files, upload_method

def render_parameters_section():
    """Render parameters section"""
    st.markdown("### 🎛️ AI Model Parameters")
    
    st.session_state.confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.1, max_value=0.9, value=0.65, step=0.05,
        help="Minimum confidence for positive findings"
    )
    
    analysis_depth = st.select_slider(
        "Analysis Depth",
        options=["Quick", "Standard", "Deep"],
        value="Standard",
        help="Deep analysis takes longer but more accurate"
    )
    
    st.session_state.num_beams = st.slider(
        "Number of Beams",
        min_value=2, max_value=10, value=5, step=1,
        help="Number of beams for beam search"
    )
    
    st.session_state.temperature = st.slider(
        "Temperature",
        min_value=0.1, max_value=1.5, value=0.8, step=0.1,
        help="Controls randomness in generation"
    )
    
    enable_ensemble = st.checkbox("Enable Ensemble Mode", value=True)
    enable_segmentation = st.checkbox("Enable Segmentation", value=True)
    
    return {
        'analysis_depth': analysis_depth,
        'enable_ensemble': enable_ensemble,
        'enable_segmentation': enable_segmentation
    }

def render_patient_info_section():
    """Render patient information section"""
    st.markdown("### 📋 Patient Information")
    
    patient_info = {
        'patient_id': st.text_input("Patient ID*", value="", placeholder="Required", key="patient_id"),
        'patient_name': st.text_input("Patient Name", value="", placeholder="Optional", key="patient_name")
    }
    
    col1, col2 = st.columns(2)
    with col1:
        patient_info['age'] = st.number_input("Age", min_value=0, max_value=120, value=50, key="age")
    with col2:
        patient_info['gender'] = st.selectbox("Gender", ["Male", "Female", "Other"], key="gender")
    
    patient_info['study_date'] = st.date_input("Study Date", value=datetime.now(), key="study_date")
    patient_info['physician'] = st.text_input("Referring Physician", value="", placeholder="Dr. name", key="physician")
    patient_info['institution'] = st.text_input("Institution", value="", placeholder="Hospital name", key="institution")
    
    patient_info['clinical_indication'] = st.text_area(
        "Clinical Indication",
        placeholder="Reason for MRI examination...",
        height=100,
        key="clinical_indication"
    )
    
    if st.button("💾 Save Patient Info", use_container_width=True):
        st.success("✅ Patient information saved!")
        # Store in session state for persistence
        st.session_state.saved_patient_info = patient_info
    
    # Load saved patient info if exists
    if 'saved_patient_info' in st.session_state:
        return st.session_state.saved_patient_info
    
    return patient_info

def render_history_section():
    """Render history section"""
    st.markdown("### 📜 Analysis History")
    
    if st.session_state.report_history:
        for idx, report in enumerate(st.session_state.report_history[-5:]):
            with st.expander(f"Report {idx+1}: {report['date']}"):
                st.write(f"**Patient:** {report['patient_name']}")
                st.write(f"**Findings:** {report['findings']}")
                st.write(f"**Confidence:** {report['confidence']:.1%}")
    else:
        st.info("No analysis history yet")
    
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.report_history = []
        st.rerun()

def render_settings_section():
    """Render settings section"""
    st.markdown("### ⚙️ Application Settings")
    
    download_format = st.multiselect(
        "Download Formats",
        ["PDF", "TXT", "CSV"],
        default=["TXT", "CSV"],
        key="download_format"
    )
    
    st.session_state.auto_save = st.checkbox("Auto-save reports to CSV", value=True, key="auto_save")
    enable_animations = st.checkbox("Enable Animations", value=True, key="enable_animations")
    
    return {
        'download_format': download_format,
        'enable_animations': enable_animations
    }