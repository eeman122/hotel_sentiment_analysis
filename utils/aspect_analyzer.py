"""
Aspect-Based Sentiment Analysis (ABSA) module.

Extracts and analyzes sentiment for specific aspects mentioned in reviews.
Uses keyword-based aspect detection combined with transformer sentiment analysis.
"""

from typing import Dict, List, Optional

from .sentiment_analyzer import predict_sentiment
from .model_loader import load_model_and_tokenizer


# Aspect-to-keywords mapping for hotel reviews
ASPECT_KEYWORDS = {
    "service": [
        "service",
        "staff",
        "reception",
        "management",
        "attendant",
        "concierge",
        "helpful",
    ],
    "room": [
        "room",
        "bed",
        "bathroom",
        "suite",
        "bedroom",
        "amenities",
        "furniture",
        "kitchen",
    ],
    "cleanliness": [
        "clean",
        "dirty",
        "hygiene",
        "spotless",
        "organized",
        "fresh",
        "stain",
        "dust",
    ],
    "location": [
        "location",
        "area",
        "near",
        "distance",
        "neighborhood",
        "downtown",
        "accessible",
        "convenient",
    ],
    "price": [
        "price",
        "cost",
        "expensive",
        "cheap",
        "value",
        "worth",
        "overpriced",
        "affordable",
        "rate",
    ],
    "wifi": ["wifi", "internet", "connection", "speed", "network", "broadband"],
    "food": [
        "food",
        "breakfast",
        "restaurant",
        "dining",
        "meals",
        "cuisine",
        "buffet",
        "menu",
    ],
    "parking": [
        "parking",
        "valet",
        "garage",
        "complimentary",
        "vehicle",
        "car",
        "lot",
    ],
    "noise": [
        "noise",
        "quiet",
        "loud",
        "sound",
        "music",
        "disturbance",
        "peaceful",
        "volume",
    ],
    "pool": ["pool", "spa", "sauna", "gym", "fitness", "facilities", "hot tub"],
}


def extract_aspects(text: str) -> List[str]:
    """
    Extract aspects mentioned in the text.
    
    Uses keyword matching to identify which aspects are discussed.
    
    Args:
        text: Input review text
        
    Returns:
        List[str]: Aspects mentioned in the text
    """
    text_lower = text.lower()
    mentioned_aspects = []
    
    for aspect, keywords in ASPECT_KEYWORDS.items():
        if any(keyword in text_lower for keyword in keywords):
            mentioned_aspects.append(aspect)
    
    return mentioned_aspects


def analyze_aspects(text: str) -> Dict[str, Dict[str, any]]:
    """
    Perform aspect-based sentiment analysis on a review.
    
    For each aspect mentioned in the review, returns the overall sentiment
    of the review (since a single model prediction covers all aspects).
    
    Args:
        text: Input review text
        
    Returns:
        dict: Mapping of aspect -> {sentiment, confidence}
        
        Example:
            {
                "service": {"sentiment": "Positive", "confidence": 0.95},
                "room": {"sentiment": "Positive", "confidence": 0.95},
            }
    """
    # Extract aspects mentioned in the text
    mentioned_aspects = extract_aspects(text)
    
    if not mentioned_aspects:
        return {}
    
    # Get overall sentiment prediction
    pred = predict_sentiment(text)
    
    # Map sentiment to each aspect
    results = {}
    for aspect in mentioned_aspects:
        results[aspect] = {
            "sentiment": pred["sentiment"],
            "confidence": pred["confidence"],
        }
    
    return results


def get_aspect_summary(aspects_dict: Dict[str, Dict[str, any]]) -> Dict[str, int]:
    """
    Create a summary of aspect sentiments.
    
    Counts positive, neutral, and negative mentions for each aspect.
    
    Args:
        aspects_dict: Dictionary of aspects and their sentiments
        
    Returns:
        dict: Aspect -> sentiment count mapping
    """
    summary = {}
    for aspect, info in aspects_dict.items():
        if aspect not in summary:
            summary[aspect] = {"Positive": 0, "Neutral": 0, "Negative": 0}
        summary[aspect][info["sentiment"]] += 1
    
    return summary


def batch_analyze_aspects(
    texts: List[str],
) -> List[Dict[str, Dict[str, any]]]:
    """
    Analyze aspects for multiple reviews.
    
    Args:
        texts: List of review texts
        
    Returns:
        List[dict]: List of aspect analysis results
    """
    return [analyze_aspects(text) for text in texts]


def get_aspect_statistics(
    aspects_list: List[Dict[str, Dict[str, any]]]
) -> Dict[str, Dict[str, int]]:
    """
    Aggregate aspect sentiment statistics across multiple reviews.
    
    Args:
        aspects_list: List of aspect dictionaries from batch_analyze_aspects
        
    Returns:
        dict: Aspect -> {Positive: count, Neutral: count, Negative: count}
    """
    stats = {}
    
    for aspects_dict in aspects_list:
        for aspect, info in aspects_dict.items():
            if aspect not in stats:
                stats[aspect] = {"Positive": 0, "Neutral": 0, "Negative": 0}
            stats[aspect][info["sentiment"]] += 1
    
    return stats


def get_aspect_list() -> List[str]:
    """
    Get the list of all available aspects.
    
    Returns:
        List[str]: List of aspect names
    """
    return list(ASPECT_KEYWORDS.keys())
