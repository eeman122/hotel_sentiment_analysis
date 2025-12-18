"""
Model loading and device management utilities for sentiment analysis.

This module handles:
- Loading the pre-trained DistilBERT model
- Tokenizer initialization
- Device detection (CUDA, MPS, CPU)
- Model caching for performance
"""

import os
from pathlib import Path
from typing import Tuple

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Model paths
PROJECT_ROOT = Path(__file__).parent.parent
MODEL_SAVE_PATH = PROJECT_ROOT / "models" / "sentiment_classifier_final"

# Model configuration
MODEL_NAME = "distilbert-base-uncased"
NUM_LABELS = 3
MAX_LENGTH = 128

# Label mapping for 3-class classification
LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}
LABEL_TO_ID = {v: k for k, v in LABEL_MAP.items()}


def detect_device() -> torch.device:
    """
    Detect the best available device for inference.
    
    Priority: CUDA > MPS (Metal Performance Shaders on Mac) > CPU
    
    Returns:
        torch.device: The device to use for model inference
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def get_device_info() -> dict:
    """
    Get detailed information about the available device.
    
    Returns:
        dict: Device information including type and name
    """
    device = detect_device()
    
    info = {"device": device, "device_type": str(device)}
    
    if device.type == "cuda":
        info["device_name"] = torch.cuda.get_device_name(0)
    elif device.type == "mps":
        info["device_name"] = "Metal Performance Shaders (Mac)"
    else:
        info["device_name"] = "CPU"
    
    return info


class SentimentModelLoader:
    """
    Singleton loader for the pre-trained sentiment analysis model.
    
    Handles model and tokenizer caching to avoid reloading on every inference.
    """
    
    _instance = None
    _model = None
    _tokenizer = None
    _device = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @classmethod
    def load(cls) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer, torch.device]:
        """
        Load the model and tokenizer. Uses caching to avoid reloading.
        
        Attempts to load fine-tuned model first, falls back to pretrained model if not found.
        
        Returns:
            Tuple[model, tokenizer, device]: The loaded model, tokenizer, and device
        """
        loader = cls()
        
        # Return cached model if already loaded
        if loader._model is not None:
            return loader._model, loader._tokenizer, loader._device
        
        # Detect device
        device = detect_device()
        
        # Try to load fine-tuned model first
        if MODEL_SAVE_PATH.exists():
            try:
                tokenizer = AutoTokenizer.from_pretrained(str(MODEL_SAVE_PATH))
                model = AutoModelForSequenceClassification.from_pretrained(
                    str(MODEL_SAVE_PATH),
                    num_labels=NUM_LABELS
                ).to(device)
                model.eval()
                
                # Cache
                loader._model = model
                loader._tokenizer = tokenizer
                loader._device = device
                
                print("✅ Using fine-tuned model from:", MODEL_SAVE_PATH)
                return model, tokenizer, device
                
            except Exception as e:
                print(f"⚠️ Failed to load fine-tuned model: {str(e)}")
                print("Falling back to pretrained model...")
        
        # Fallback: Use pretrained sentiment model from HuggingFace
        try:
            fallback_model_name = "distilbert-base-uncased-finetuned-sst-2-english"
            print(f"📥 Loading pretrained model: {fallback_model_name}")
            
            tokenizer = AutoTokenizer.from_pretrained(fallback_model_name)
            model = AutoModelForSequenceClassification.from_pretrained(
                fallback_model_name
            ).to(device)
            model.eval()
            
            # Cache
            loader._model = model
            loader._tokenizer = tokenizer
            loader._device = device
            
            print("✅ Pretrained model loaded successfully")
            print(f"📌 Note: Using 2-class model (Negative/Positive)")
            print(f"📌 Train and save your fine-tuned 3-class model to use the full dataset")
            return model, tokenizer, device
            
        except Exception as e:
            raise RuntimeError(f"Failed to load any model: {str(e)}")
    
    @classmethod
    def clear_cache(cls):
        """Clear the cached model to free memory."""
        cls._model = None
        cls._tokenizer = None
        cls._device = None


def load_model_and_tokenizer() -> Tuple[AutoModelForSequenceClassification, AutoTokenizer, torch.device]:
    """
    Convenience function to load model and tokenizer.
    
    Returns:
        Tuple[model, tokenizer, device]: The loaded model, tokenizer, and device
    """
    return SentimentModelLoader.load()
