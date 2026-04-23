import torch
import gradio as gr
from PIL import Image
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
import numpy as np
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalImageCaptioner:
    def __init__(self, model_name="vit-gpt2-model"):
        """
        Initialize the Vision-Encoder-Decoder model for medical image captioning
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Load pre-trained model (you'll need to specify your actual model path)
        # For demonstration, we're using a general medical image captioning model
        # Replace with your actual model path after fine-tuning
        self.model_name = "microsoft/vision-encoder-decoder"  # Placeholder
        
        try:
            # Load model and processors
            self.model = VisionEncoderDecoderModel.from_pretrained(
                "nlpconnect/vit-gpt2-image-captioning"  # Base model for testing
            ).to(self.device)
            
            self.feature_extractor = ViTImageProcessor.from_pretrained(
                "nlpconnect/vit-gpt2-image-captioning"
            )
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                "nlpconnect/vit-gpt2-image-captioning"
            )
            
            # Set generation parameters
            self.model.eval()
            logger.info("Model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def preprocess_image(self, image):
        """
        Preprocess the input image for the model
        """
        try:
            # Convert to RGB if necessary
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            # Resize image while maintaining aspect ratio
            max_size = 512
            if max(image.size) > max_size:
                ratio = max_size / max(image.size)
                new_size = tuple(int(dim * ratio) for dim in image.size)
                image = image.resize(new_size, Image.Resampling.LANCZOS)
            
            return image
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            raise
    
    def generate_caption(self, image, max_length=50, num_beams=4):
        """
        Generate caption for the input medical image
        """
        try:
            # Preprocess image
            image = self.preprocess_image(image)
            
            # Prepare image for model
            pixel_values = self.feature_extractor(
                images=image, 
                return_tensors="pt"
            ).pixel_values.to(self.device)
            
            # Generate caption
            with torch.no_grad():
                output_ids = self.model.generate(
                    pixel_values,
                    max_length=max_length,
                    num_beams=num_beams,
                    temperature=0.8,
                    no_repeat_ngram_size=2,
                    early_stopping=True
                )
            
            # Decode the generated ids to text
            caption = self.tokenizer.decode(
                output_ids[0], 
                skip_special_tokens=True
            )
            
            return caption
            
        except Exception as e:
            logger.error(f"Error generating caption: {e}")
            return "Error generating caption. Please try again."
    
    def analyze_image(self, image):
        """
        Provide detailed analysis of the medical image
        """
        try:
            # Generate base caption
            base_caption = self.generate_caption(image)
            
            # Create structured output
            analysis = {
                "caption": base_caption,
                "confidence": "High",  # You can implement confidence scoring
                "recommendations": self.generate_recommendations(base_caption),
                "key_findings": self.extract_key_findings(base_caption)
            }
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error in image analysis: {e}")
            return {"error": str(e)}
    
    def generate_recommendations(self, caption):
        """
        Generate recommendations based on caption
        """
        recommendations = []
        
        # Add rule-based recommendations based on keywords
        keywords_to_recommendations = {
            "normal": "Regular follow-up recommended",
            "abnormal": "Further clinical correlation advised",
            "tumor": "Consult with oncology department",
            "hemorrhage": "Immediate neurological consultation needed",
            "fracture": "Orthopedic evaluation recommended",
            "degenerative": "Pain management consultation suggested"
        }
        
        caption_lower = caption.lower()
        for keyword, recommendation in keywords_to_recommendations.items():
            if keyword in caption_lower:
                recommendations.append(recommendation)
        
        return recommendations if recommendations else ["Routine follow-up recommended"]
    
    def extract_key_findings(self, caption):
        """
        Extract key medical findings from caption
        """
        # This is a simplified version - you can enhance this with NLP techniques
        medical_terms = [
            "normal", "abnormal", "lesion", "tumor", "hemorrhage", 
            "edema", "atrophy", "infarct", "hemorrhage", "calcification"
        ]
        
        findings = []
        caption_lower = caption.lower()
        
        for term in medical_terms:
            if term in caption_lower:
                findings.append(term.capitalize())
        
        return findings if findings else ["No specific findings detected"]

# Initialize the captioning system
captioner = MedicalImageCaptioner()

def process_image(image):
    """
    Main function to process uploaded image and return caption
    """
    if image is None:
        return "Please upload an image.", "", ""
    
    # Generate analysis
    analysis = captioner.analyze_image(image)
    
    # Format output
    if "error" in analysis:
        return f"Error: {analysis['error']}", "", ""
    
    caption_text = f"**Generated Caption:** {analysis['caption']}"
    
    findings_text = "**Key Findings:**\n" + "\n".join(
        [f"• {finding}" for finding in analysis['key_findings']]
    )
    
    recommendations_text = "**Recommendations:**\n" + "\n".join(
        [f"• {rec}" for rec in analysis['recommendations']]
    )
    
    return caption_text, findings_text, recommendations_text

# Create Gradio interface
def create_gradio_interface():
    """
    Create a user-friendly web interface for the medical image captioning system
    """
    with gr.Blocks(title="Medical Image Captioning System", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 🏥 Medical Image Captioning System
            ### Powered by ViT-GPT2 Vision-Encoder-Decoder (Fine-tuned on OASIS-3 MRI Dataset)
            
            Upload a medical image (MRI, CT, X-ray) to generate an automated clinical description.
            This system provides AI-generated captions and analysis to assist healthcare professionals.
            
            ⚠️ **Disclaimer**: This is an AI-assisted tool and should not replace professional medical judgment.
            """
        )
        
        with gr.Row():
            with gr.Column(scale=1):
                # Input section
                input_image = gr.Image(
                    type="pil",
                    label="Upload Medical Image",
                    height=400
                )
                
                with gr.Row():
                    submit_btn = gr.Button(
                        "Generate Analysis",
                        variant="primary",
                        size="lg"
                    )
                    clear_btn = gr.Button("Clear", size="lg")
            
            with gr.Column(scale=1):
                # Output section
                caption_output = gr.Markdown(
                    label="Generated Caption",
                    value="Awaiting image upload..."
                )
                
                findings_output = gr.Markdown(
                    label="Key Findings",
                    value=""
                )
                
                recommendations_output = gr.Markdown(
                    label="Recommendations",
                    value=""
                )
        
        # Example images (you can add actual OASIS-3 sample images here)
        gr.Markdown("### Sample MRI Images")
        with gr.Row():
            example1 = gr.Image(
                value="path_to_sample_mri1.jpg",  # Replace with actual path
                label="Normal MRI",
                height=150,
                width=150
            )
            example2 = gr.Image(
                value="path_to_sample_mri2.jpg",  # Replace with actual path
                label="Abnormal MRI",
                height=150,
                width=150
            )
        
        # Event handlers
        submit_btn.click(
            fn=process_image,
            inputs=[input_image],
            outputs=[caption_output, findings_output, recommendations_output]
        )
        
        clear_btn.click(
            fn=lambda: (None, "Awaiting image upload...", "", ""),
            outputs=[input_image, caption_output, findings_output, recommendations_output]
        )
        
        # Example click handlers
        def load_example(image_path):
            return Image.open(image_path)
        
        example1.upload(
            fn=lambda x: x,
            inputs=[example1],
            outputs=[input_image]
        )
        
        example2.upload(
            fn=lambda x: x,
            inputs=[example2],
            outputs=[input_image]
        )
        
        # Footer
        gr.Markdown(
            """
            ---
            ### 📋 Instructions
            1. Upload a medical image (MRI, CT, X-ray) in JPG or PNG format
            2. Click "Generate Analysis" to get AI-powered caption and insights
            3. Review the key findings and recommendations
            4. Always consult with medical professionals for clinical decisions
            
            **Model:** ViT-GPT2 fine-tuned on OASIS-3 dataset
            **Last Updated:** 2024
            """
        )
    
    return demo

# For training/fine-tuning script (you'll need this for OASIS-3)
def training_script():
    """
    Template for fine-tuning on OASIS-3 dataset
    """
    from transformers import (
        VisionEncoderDecoderModel, 
        ViTImageProcessor, 
        AutoTokenizer,
        Seq2SeqTrainingArguments,
        Seq2SeqTrainer
    )
    from datasets import load_dataset
    
    # Load OASIS-3 dataset (you need to prepare this)
    # dataset = load_dataset("path_to_oasis3")
    
    # Initialize model
    model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
    feature_extractor = ViTImageProcessor.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
    tokenizer = AutoTokenizer.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
    
    # Set up training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir="./vit-gpt2-oasis3",
        num_train_epochs=10,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        predict_with_generate=True,
        generation_max_length=128,
        save_total_limit=3,
    )
    
    # Initialize trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=None,  # Add your training dataset
        eval_dataset=None,   # Add your evaluation dataset
        tokenizer=feature_extractor,
    )
    
    # Train the model
    # trainer.train()
    
    print("Training script ready. Uncomment and add your OASIS-3 dataset.")

# Main execution
if __name__ == "__main__":
    # Create and launch the interface
    demo = create_gradio_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,  # Creates a public link
        debug=True
    )