"""
Core sentiment analysis functions extracted from the notebook.

Provides:
- Text preprocessing
- Sentiment prediction with probabilities
- Sentiment intensity assessment
"""

import re
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .model_loader import load_model_and_tokenizer, LABEL_MAP, MAX_LENGTH


def preprocess_text(text: str) -> str:
    """
    Clean and preprocess text for sentiment analysis.
    
    Removes:
    - URLs and web addresses
    - HTML tags
    - Extra whitespace
    - Special characters (except punctuation used in sentiment)
    
    Args:
        text: Raw input text
        
    Returns:
        str: Cleaned text
    """
    text = re.sub(r"http\S+|www\S+", "", text)  # Remove URLs
    text = re.sub(r"<.*?>", "", text)  # Remove HTML tags
    text = re.sub(r"\s+", " ", text)  # Remove extra whitespace
    text = re.sub(r"[^\w\s\.!?\']", "", text)  # Remove special chars
    return text.strip()


def predict_sentiment(
    text: str,
    model: Optional[AutoModelForSequenceClassification] = None,
    tokenizer: Optional[AutoTokenizer] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, any]:
    """
    Predict sentiment for a given text.
    
    Returns probabilities for all 3 classes: Negative, Neutral, Positive
    
    Args:
        text: Input review text
        model: Pre-loaded model (optional, loads if not provided)
        tokenizer: Pre-loaded tokenizer (optional, loads if not provided)
        device: Torch device (optional, auto-detected if not provided)
        
    Returns:
        dict: Contains:
            - sentiment: Predicted sentiment label
            - confidence: Probability of predicted class
            - negative_prob: Probability of negative class
            - neutral_prob: Probability of neutral class
            - positive_prob: Probability of positive class
    """
    # Load model and tokenizer if not provided
    if model is None or tokenizer is None or device is None:
        model, tokenizer, device = load_model_and_tokenizer()
    
    # Preprocess text
    text = preprocess_text(text)
    
    # Tokenize
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
    ).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)
    
    # Get predictions
    pred_label = torch.argmax(logits, dim=1).item()
    confidence = probs[0][pred_label].item()
    
    # Handle both 2-class (pretrained) and 3-class (fine-tuned) models
    num_classes = logits.shape[1]
    
    if num_classes == 2:
        # 2-class model (Negative=0, Positive=1)
        # Map to 3-class format: Negative, Neutral, Positive
        return {
            "sentiment": "Positive" if pred_label == 1 else "Negative",
            "confidence": confidence,
            "negative_prob": probs[0][0].item(),
            "neutral_prob": 0.0,  # Not used in 2-class model
            "positive_prob": probs[0][1].item(),
            "label": pred_label,
            "model_type": "2-class (pretrained)",
        }
    else:
        # 3-class model (Negative=0, Neutral=1, Positive=2)
        return {
            "sentiment": LABEL_MAP[pred_label],
            "confidence": confidence,
            "negative_prob": probs[0][0].item(),
            "neutral_prob": probs[0][1].item(),
            "positive_prob": probs[0][2].item(),
            "label": pred_label,
            "model_type": "3-class (fine-tuned)",
        }


def assess_sentiment_intensity(
    sentiment: str, confidence: float
) -> str:
    """
    Assess the intensity level of a sentiment prediction.
    
    Intensity levels:
    - Very Strong: confidence > 0.90
    - Strong: confidence > 0.75
    - Moderate: otherwise
    - Clear: (for neutral) confidence > 0.60
    - Ambiguous: (for neutral) confidence <= 0.60
    
    Args:
        sentiment: Sentiment label ("Negative", "Neutral", "Positive")
        confidence: Model confidence score [0, 1]
        
    Returns:
        str: Intensity level description
    """
    if sentiment == "Positive":
        if confidence > 0.90:
            return "Very Strong Positive"
        elif confidence > 0.75:
            return "Strong Positive"
        else:
            return "Moderate Positive"
    elif sentiment == "Negative":
        if confidence > 0.90:
            return "Very Strong Negative"
        elif confidence > 0.75:
            return "Strong Negative"
        else:
            return "Moderate Negative"
    else:  # Neutral
        if confidence > 0.60:
            return "Clear Neutral"
        else:
            return "Ambiguous Neutral"


def batch_predict_sentiment(
    texts: List[str],
    model: Optional[AutoModelForSequenceClassification] = None,
    tokenizer: Optional[AutoTokenizer] = None,
    device: Optional[torch.device] = None,
) -> List[Dict[str, any]]:
    """
    Predict sentiment for multiple texts efficiently.
    
    Args:
        texts: List of input review texts
        model: Pre-loaded model (optional)
        tokenizer: Pre-loaded tokenizer (optional)
        device: Torch device (optional)
        
    Returns:
        List[dict]: List of prediction dictionaries (same format as predict_sentiment)
    """
    # Load model and tokenizer if not provided
    if model is None or tokenizer is None or device is None:
        model, tokenizer, device = load_model_and_tokenizer()
    
    results = []
    for text in texts:
        pred = predict_sentiment(text, model, tokenizer, device)
        results.append(pred)
    
    return results


def predict_proba_wrapper(texts: List[str]) -> torch.Tensor:
    """
    Wrapper function for LIME explainability.
    
    Returns probabilities in format compatible with LIME:
    [negative_prob, neutral_prob, positive_prob]
    
    Args:
        texts: List of input texts
        
    Returns:
        ndarray: Shape (n_texts, 3) with class probabilities
    """
    import numpy as np
    
    model, tokenizer, device = load_model_and_tokenizer()
    
    preds = []
    for text in texts:
        pred = predict_sentiment(text, model, tokenizer, device)
        preds.append([pred["negative_prob"], pred["neutral_prob"], pred["positive_prob"]])
    
    return np.array(preds)
