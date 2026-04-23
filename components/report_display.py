import streamlit as st
from datetime import datetime
import random

def render_report_header():
    """Render the main report header"""
    st.markdown("""
        <div class="report-header">
            <h1>MRI Brain Analysis Report</h1>
            <p>Powered by Ensemble AI Models | Multi-File Support | Batch Processing</p>
        </div>
    """, unsafe_allow_html=True)

def render_patient_info_section(patient_info):
    """Render patient information section"""
    st.markdown(f'''
    <div class="report-section">
        <div class="section-title">1. Patient Information</div>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
            <div>
                <strong>Patient ID:</strong> {patient_info.get('patient_id', f"MR{random.randint(10000, 99999)}")}<br>
                <strong>Patient Name:</strong> {patient_info.get('patient_name', 'Not Provided')}<br>
                <strong>Age / Gender:</strong> {patient_info.get('age', 50)} / {patient_info.get('gender', 'Not Specified')}
            </div>
            <div>
                <strong>Study Date:</strong> {patient_info.get('study_date', datetime.now()).strftime("%Y-%m-%d")}<br>
                <strong>Referring Physician:</strong> {patient_info.get('physician', 'Dr. AI Assistant')}<br>
                <strong>Institution:</strong> {patient_info.get('institution', 'AI Medical Center')}
            </div>
        </div>
    </div>
    ''', unsafe_allow_html=True)

def render_clinical_indication_section(clinical_indication):
    """Render clinical indication section"""
    st.markdown(f'''
    <div class="report-section">
        <div class="section-title">2. Clinical Indication</div>
        <strong>Reason for MRI examination:</strong> {clinical_indication if clinical_indication else "Routine screening"}
    </div>
    ''', unsafe_allow_html=True)

def render_modality_section(report):
    """Render imaging modality section"""
    sequences_html = "".join([f"- {seq}<br>" for seq in report['sequences']])
    st.markdown(f'''
    <div class="report-section">
        <div class="section-title">3. Imaging Modality and Technique</div>
        <strong>Modality:</strong> MRI Brain<br>
        <strong>MRI Sequences Used:</strong><br>
        {sequences_html}
    </div>
    ''', unsafe_allow_html=True)

def render_ai_model_section(report):
    """Render AI model information section"""
    st.markdown(f'''
    <div class="report-section">
        <div class="section-title">4. AI Model Information</div>
        <strong>Model Name:</strong> {report['ai_info']['model_name']}<br>
        <strong>Model Architecture:</strong> {report['ai_info']['architecture']}<br>
        <strong>Model Version:</strong> {report['ai_info']['version']}<br>
        <strong>Training Dataset:</strong> {report['ai_info']['dataset']}<br>
        <strong>Confidence Threshold:</strong> {report['ai_info']['confidence_threshold']}
    </div>
    ''', unsafe_allow_html=True)

def render_brain_structures_section(report):
    """Render brain structures evaluation section"""
    st.markdown(f'''
    <div class="report-section">
        <div class="section-title">5. AI Automated Image Analysis</div>
        <strong>Brain Structures Evaluation</strong><br>
        <table style="width:100%; border-collapse: collapse;">
            <tr style="background: #145C9E; color: white;">
                <th style="padding: 0.5rem;">Structure</th>
                <th style="padding: 0.5rem;">Finding</th>
            </tr>
            <tr>
                <td>Brain Parenchyma</td>
                <td>{report['brain_evaluation']['parenchyma']}</td>
            </tr>
            <tr>
                <td>White Matter</td>
                <td>{report['brain_evaluation']['white_matter']}</td>
            </tr>
            <tr>
                <td>Ventricular System</td>
                <td>{report['brain_evaluation']['ventricles']}</td>
            </tr>
            <tr>
                <td>Basal Ganglia & Thalami</td>
                <td>{report['brain_evaluation']['basal_ganglia']}</td>
            </tr>
            <tr>
                <td>Cerebellum & Brainstem</td>
                <td>{report['brain_evaluation']['cerebellum']}</td>
            </tr>
            <tr>
                <td>Midline Structures</td>
                <td>Midline shift {report['brain_evaluation']['midline_shift']}</td>
            </tr>
        </table>
    </div>
    ''', unsafe_allow_html=True)

def render_lesion_detection_section(report):
    """Render lesion detection section"""
    st.markdown('<div class="report-section"><div class="section-title">6. AI Lesion Detection</div>', unsafe_allow_html=True)
    
    if report['lesions']:
        for lesion in report['lesions']:
            st.markdown(f'''
            <div style="background: #f8d7da; padding: 1rem; border-radius: 5px; margin: 0.5rem 0;">
                <strong>Type:</strong> {lesion['type']}<br>
                <strong>Location:</strong> {lesion['location']}<br>
                <strong>Size:</strong> {lesion['size']} mm<br>
                <strong>Confidence:</strong> {lesion['confidence']:.1%}
            </div>
            ''', unsafe_allow_html=True)
    else:
        st.markdown('<strong>No lesions detected</strong>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

def render_tumor_classification_section(report):
    """Render tumor classification section"""
    st.markdown('<div class="report-section"><div class="section-title">7. Tumor Detection and Classification</div>', unsafe_allow_html=True)
    
    if report['tumor_info']['present']:
        st.markdown(f'''
        <strong>Tumor Presence:</strong> Yes<br>
        <strong>Location:</strong> {report['tumor_info']['location']}<br>
        <strong>Maximum Diameter:</strong> {report['tumor_info']['diameter']} mm<br>
        <strong>Tumor Volume:</strong> {report['tumor_info']['volume']} cm³<br>
        <strong>AI Tumor Type Prediction:</strong> {report['tumor_info']['type_prediction']}<br>
        <strong>Probability Score:</strong> {report['tumor_info']['probability']:.1%}
        ''', unsafe_allow_html=True)
    else:
        st.markdown('<strong>No tumor detected</strong>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

def render_performance_metrics_section(report):
    """Render performance metrics section"""
    st.markdown(f'''
    <div class="report-section">
        <div class="section-title">8. Performance Metrics (For Research Use)</div>
        <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem;">
            <div class="metric-card">
                <div style="font-size: 1.5rem;">{report['performance']['accuracy']:.1%}</div>
                <div>Accuracy</div>
            </div>
            <div class="metric-card">
                <div style="font-size: 1.5rem;">{report['performance']['sensitivity']:.1%}</div>
                <div>Sensitivity</div>
            </div>
            <div class="metric-card">
                <div style="font-size: 1.5rem;">{report['performance']['specificity']:.1%}</div>
                <div>Specificity</div>
            </div>
        </div>
    </div>
    ''', unsafe_allow_html=True)

def render_impression_section(report):
    """Render AI impression section"""
    st.markdown(f'''
    <div class="report-section">
        <div class="section-title">9. AI Impression</div>
        <div style="background: #2226a8; padding: 1rem; border-radius: 5px;">
            {report['impression']}
        </div>
    </div>
    ''', unsafe_allow_html=True)

def render_recommendation_section(report):
    """Render recommendation section"""
    st.markdown(f'''
    <div class="report-section">
        <div class="section-title">10. Recommendation</div>
        <ul>
            <li>{'Immediate radiologist review recommended' if report['lesions'] else 'Routine radiologist review'}</li>
            <li>Clinical correlation advised</li>
            <li>{'Follow-up imaging with contrast suggested' if report['lesions'] else 'Follow-up in 12 months if clinically indicated'}</li>
        </ul>
    </div>
    ''', unsafe_allow_html=True)

def render_disclaimer():
    """Render disclaimer section"""
    st.markdown("""
        <div style="background: #ad2d56; padding: 1rem; border-radius: 5px; margin: 1rem 0;">
            <strong>⚠️ AI System Disclaimer</strong><br>
            This report is generated by AI and must be reviewed by a qualified radiologist.
            Not for clinical decision-making without professional validation.
        </div>
    """, unsafe_allow_html=True)

def render_footer():
    """Render footer"""
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; color: #666; padding: 1rem;">
            <p>MRI Brain Analysis System | Version 5.0</p>
            <p style="font-size: 0.8rem;">© 2026 - For Research Purposes Only</p>
        </div>
    """, unsafe_allow_html=True)