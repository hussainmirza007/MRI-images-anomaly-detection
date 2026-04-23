# train_oasis3.py
import torch
from transformers import (
    VisionEncoderDecoderModel,
    ViTImageProcessor,
    AutoTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)
from datasets import Dataset
import pandas as pd
from PIL import Image
import os

class OASIS3Dataset:
    def __init__(self, image_dir, caption_file, feature_extractor, tokenizer):
        """
        Prepare OASIS-3 dataset for training
        """
        self.image_dir = image_dir
        self.captions = pd.read_csv(caption_file)
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        
    def __len__(self):
        return len(self.captions)
    
    def __getitem__(self, idx):
        # Get image and caption
        row = self.captions.iloc[idx]
        image_path = os.path.join(self.image_dir, row['image_name'])
        caption = row['caption']
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        pixel_values = self.feature_extractor(
            images=image, 
            return_tensors="pt"
        ).pixel_values.squeeze()
        
        # Tokenize caption
        labels = self.tokenizer(
            caption,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).input_ids.squeeze()
        
        return {
            "pixel_values": pixel_values,
            "labels": labels
        }

def fine_tune_on_oasis3():
    """
    Fine-tune the model on OASIS-3 dataset
    """
    # Initialize model and processors
    model_name = "nlpconnect/vit-gpt2-image-captioning"
    
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    feature_extractor = ViTImageProcessor.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Set special tokens
    tokenizer.pad_token = tokenizer.eos_token
    model.config.decoder_start_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    
    # Prepare datasets (adjust paths to your OASIS-3 data)
    train_dataset = OASIS3Dataset(
        image_dir="path/to/oasis3/images/train",
        caption_file="path/to/oasis3/captions/train.csv",
        feature_extractor=feature_extractor,
        tokenizer=tokenizer
    )
    
    eval_dataset = OASIS3Dataset(
        image_dir="path/to/oasis3/images/val",
        caption_file="path/to/oasis3/captions/val.csv",
        feature_extractor=feature_extractor,
        tokenizer=tokenizer
    )
    
    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir="./vit-gpt2-oasis3-finetuned",
        num_train_epochs=10,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=100,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=128,
        save_total_limit=3,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=4,
        remove_unused_columns=False,
    )
    
    # Initialize trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=feature_extractor,
    )
    
    # Train
    trainer.train()
    
    # Save the final model
    trainer.save_model("./vit-gpt2-oasis3-final")
    tokenizer.save_pretrained("./vit-gpt2-oasis3-final")
    feature_extractor.save_pretrained("./vit-gpt2-oasis3-final")
    
    print("Fine-tuning complete! Model saved to ./vit-gpt2-oasis3-final")

if __name__ == "__main__":
    fine_tune_on_oasis3()