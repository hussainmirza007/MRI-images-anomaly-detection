# components/visualizations.py
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

def create_confidence_gauge(confidence, title="Confidence Score"):
    """Create a gauge chart for confidence scores"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = confidence * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 50], 'color': "lightgray"},
                {'range': [50, 80], 'color': "gray"},
                {'range': [80, 100], 'color': "darkgray"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 80
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig

def create_performance_radar(performance_metrics):
    """Create a radar chart for performance metrics"""
    categories = list(performance_metrics.keys())
    values = [v * 100 for v in performance_metrics.values()]
    
    fig = go.Figure(data=go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        marker=dict(color='rgba(20, 92, 158, 0.8)')
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )),
        showlegend=False,
        height=400
    )
    
    return fig

def create_findings_pie_chart(lesions):
    """Create a pie chart for lesion types"""
    if not lesions:
        return None
    
    lesion_types = [lesion['type'] for lesion in lesions]
    lesion_counts = {t: lesion_types.count(t) for t in set(lesion_types)}
    
    fig = px.pie(
        values=list(lesion_counts.values()),
        names=list(lesion_counts.keys()),
        title="Lesion Distribution"
    )
    
    fig.update_layout(height=400)
    return fig