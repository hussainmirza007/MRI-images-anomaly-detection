# utils/file_handlers.py
import streamlit as st
from PIL import Image
import zipfile
import io

def process_uploaded_files(uploaded_files, upload_method):
    """Process uploaded files based on upload method"""
    if uploaded_files is None:
        return None
    
    processed_files = []
    
    try:
        if upload_method == "Single Image":
            # Handle single image upload
            if uploaded_files is not None:
                # Check if it's a file or already an image
                if isinstance(uploaded_files, Image.Image):
                    processed_files.append(uploaded_files)
                else:
                    processed_files.append(uploaded_files)
        
        elif upload_method == "Multiple Images":
            # Handle multiple image upload
            if uploaded_files and isinstance(uploaded_files, list):
                for file in uploaded_files:
                    if file is not None:
                        processed_files.append(file)
        
        elif upload_method == "ZIP Archive":
            # Handle ZIP file upload
            if uploaded_files is not None:
                try:
                    with zipfile.ZipFile(uploaded_files, 'r') as zip_ref:
                        for file_name in zip_ref.namelist():
                            if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                                image_data = zip_ref.read(file_name)
                                img = Image.open(io.BytesIO(image_data))
                                processed_files.append(img)
                    if processed_files:
                        st.success(f"✅ Loaded {len(processed_files)} images from ZIP")
                except Exception as e:
                    st.error(f"Error processing ZIP file: {e}")
                    return None
        
        return processed_files if processed_files else None
        
    except Exception as e:
        st.error(f"Error processing files: {e}")
        return None

def load_image(uploaded_file):
    """Load image from uploaded file"""
    if uploaded_file is None:
        return None
    
    try:
        if isinstance(uploaded_file, Image.Image):
            return uploaded_file
        else:
            return Image.open(uploaded_file)
    except Exception as e:
        st.error(f"Error loading image: {e}")
        return None

def display_image_grid(images, max_cols=4):
    """Display images in a grid"""
    if not images:
        return
    
    # Limit to first 8 images to avoid overcrowding
    display_images = images[:8]
    
    # Create rows of images
    for i in range(0, len(display_images), max_cols):
        cols = st.columns(min(max_cols, len(display_images) - i))
        for j, col in enumerate(cols):
            idx = i + j
            if idx < len(display_images):
                with col:
                    try:
                        img = display_images[idx]
                        if not isinstance(img, Image.Image):
                            img = load_image(img)
                        
                        if img:
                            # Convert to grayscale for display
                            if img.mode != 'L':
                                img = img.convert('L')
                            
                            st.image(img, caption=f"Image {idx+1}", use_container_width=True)
                    except Exception as e:
                        st.error(f"Error displaying image {idx+1}")

def validate_image(file):
    """Validate if uploaded file is a valid image"""
    try:
        if isinstance(file, Image.Image):
            return True
        img = Image.open(file)
        img.verify()  # Verify it's an image
        return True
    except:
        return False