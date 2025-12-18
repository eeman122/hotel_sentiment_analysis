"""
Utility modules for sentiment analysis dashboard.

Exports:
- model_loader: Model initialization and device management
- sentiment_analyzer: Core sentiment analysis functions
- aspect_analyzer: Aspect-based sentiment analysis
- eda_visualizations: Interactive visualization utilities
"""

from .model_loader import (
    load_model_and_tokenizer,
    detect_device,
    get_device_info,
    SentimentModelLoader,
)

from .sentiment_analyzer import (
    predict_sentiment,
    batch_predict_sentiment,
    assess_sentiment_intensity,
    preprocess_text,
    predict_proba_wrapper,
)

from .aspect_analyzer import (
    analyze_aspects,
    batch_analyze_aspects,
    extract_aspects,
    get_aspect_statistics,
    get_aspect_list,
)

__all__ = [
    # model_loader
    "load_model_and_tokenizer",
    "detect_device",
    "get_device_info",
    "SentimentModelLoader",
    # sentiment_analyzer
    "predict_sentiment",
    "batch_predict_sentiment",
    "assess_sentiment_intensity",
    "preprocess_text",
    "predict_proba_wrapper",
    # aspect_analyzer
    "analyze_aspects",
    "batch_analyze_aspects",
    "extract_aspects",
    "get_aspect_statistics",
    "get_aspect_list",
]
