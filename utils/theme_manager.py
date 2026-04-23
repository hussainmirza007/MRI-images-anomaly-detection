import streamlit as st

def toggle_theme():
    """Toggle between light and dark theme"""
    if st.session_state.theme == 'light':
        st.session_state.theme = 'dark'
    else:
        st.session_state.theme = 'light'

def get_theme_colors():
    """Get theme colors based on current theme"""
    if st.session_state.theme == 'dark':
        return {
            'bg': '#1E1E1E',
            'text': '#FFFFFF',
            'card': '#2D2D2D',
            'border': '#404040'
        }
    else:
        return {
            'bg': '#FFFFFF',
            'text': '#000000',
            'card': '#F8F9FA',
            'border': '#E0E0E0'
        }

def render_theme_toggle():
    """Render theme toggle button"""
    col1, col2, col3 = st.columns([6, 1, 1])
    with col2:
        if st.button("🌙 Dark" if st.session_state.theme == 'light' else "☀️ Light"):
            toggle_theme()
            st.rerun()