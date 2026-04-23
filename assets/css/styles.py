def get_css(theme_bg, theme_text, theme_card, theme_border):
    """Return CSS styles based on theme"""
    return f"""
    <style>
    /* Main container */
    .stApp {{
        background-color: {theme_bg};
        color: {theme_text};
    }}
    
    /* Report header */
    .report-header {{
        background: linear-gradient(135deg, #0B4F6C 0%, #145C9E 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        animation: fadeIn 1s ease-in;
    }}
    
    /* Report sections */
    .report-section {{
        background-color: {theme_card};
        padding: 1.5rem;
        border-radius: 8px;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        border-left: 4px solid #145C9E;
        animation: slideIn 0.5s ease-out;
        color: {theme_text};
        border: 1px solid {theme_border};
    }}
    
    /* Section titles */
    .section-title {{
        color: #145C9E;
        font-weight: bold;
        font-size: 1.3rem;
        border-bottom: 2px solid #145C9E;
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
    }}
    
    /* Animations */
    @keyframes fadeIn {{
        from {{ opacity: 0; }}
        to {{ opacity: 1; }}
    }}
    
    @keyframes slideIn {{
        from {{ transform: translateY(20px); opacity: 0; }}
        to {{ transform: translateY(0); opacity: 1; }}
    }}
    
    @keyframes pulse {{
        0% {{ transform: scale(1); }}
        50% {{ transform: scale(1.05); }}
        100% {{ transform: scale(1); }}
    }}
    
    /* Loading animation */
    .loading-spinner {{
        border: 4px solid #f3f3f3;
        border-top: 4px solid #145C9E;
        border-radius: 50%;
        width: 40px;
        height: 40px;
        animation: spin 1s linear infinite;
        margin: 20px auto;
    }}
    
    @keyframes spin {{
        0% {{ transform: rotate(0deg); }}
        100% {{ transform: rotate(360deg); }}
    }}
    
    /* Button hover animation */
    .stButton > button {{
        transition: all 0.3s ease;
    }}
    
    .stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }}
    
    /* Info box */
    .info-box {{
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        animation: pulse 2s infinite;
    }}
    
    /* Card hover effect */
    .report-section:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
        transition: all 0.3s ease;
    }}
    
    /* Metric cards */
    .metric-card {{
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        animation: fadeIn 0.5s ease-in;
    }}
    
    /* Success animation */
    @keyframes successPop {{
        0% {{ transform: scale(0.8); opacity: 0; }}
        100% {{ transform: scale(1); opacity: 1; }}
    }}
    
    .success-message {{
        background: #28a745;
        color: white;
        padding: 1rem;
        border-radius: 5px;
        animation: successPop 0.5s ease-out;
    }}
    </style>
    """