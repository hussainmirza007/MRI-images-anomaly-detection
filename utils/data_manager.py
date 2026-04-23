import streamlit as st
import pandas as pd
from datetime import datetime
import random

def save_to_history(report, patient_name, findings, confidence):
    """Save report to history"""
    st.session_state.report_history.append({
        'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'patient_name': patient_name,
        'findings': findings,
        'confidence': confidence
    })

def save_patient_data(patient_info, findings):
    """Save patient data to session state"""
    new_data = {
        'Patient_ID': patient_info['patient_id'] if patient_info['patient_id'] else f"MR{random.randint(10000, 99999)}",
        'Patient_Name': patient_info['patient_name'] if patient_info['patient_name'] else "Unknown",
        'Age': patient_info['age'] if patient_info['age'] else 50,
        'Gender': patient_info['gender'] if patient_info['gender'] else "Not Specified",
        'Study_Date': patient_info['study_date'].strftime("%Y-%m-%d") if patient_info['study_date'] else datetime.now().strftime("%Y-%m-%d"),
        'Findings': findings,
        'Report_Generated': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    st.session_state.patient_data.append(new_data)

def generate_txt_report(all_reports):
    """Generate TXT report from all reports"""
    txt_content = ""
    for idx, report in enumerate(all_reports):
        txt_content += f"\n{'='*50}\n"
        txt_content += f"REPORT {idx + 1}\n"
        txt_content += f"{'='*50}\n"
        txt_content += f"Findings: {'Abnormal' if report['lesions'] else 'Normal'}\n"
        txt_content += f"Impression: {report['impression']}\n"
    return txt_content

def generate_csv_data(all_reports):
    """Generate CSV data from all reports"""
    csv_data = []
    for idx, report in enumerate(all_reports):
        csv_data.append({
            'Report': idx + 1,
            'Findings': 'Abnormal' if report['lesions'] else 'Normal',
            'Lesion_Count': len(report['lesions']),
            'Confidence': report['lesions'][0]['confidence'] if report['lesions'] else 'N/A'
        })
    return pd.DataFrame(csv_data)