"""
Interactive EDA visualization utilities using hvPlot and Panel.

Provides functions to create interactive charts suitable for Streamlit
that display data distributions, trends, and aspect analysis.
"""

from typing import Dict, List, Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def create_sentiment_distribution_chart(
    sentiment_counts: Dict[str, int], title: str = "Sentiment Distribution"
) -> plt.Figure:
    """
    Create a bar chart showing sentiment distribution.
    
    Args:
        sentiment_counts: Dictionary of sentiment -> count
        title: Chart title
        
    Returns:
        matplotlib.figure.Figure: The chart figure
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    sentiments = list(sentiment_counts.keys())
    counts = list(sentiment_counts.values())
    
    colors = {
        "Positive": "#51cf66",
        "Neutral": "#339af0",
        "Negative": "#ff6b6b"
    }
    bar_colors = [colors.get(s, "#999999") for s in sentiments]
    
    bars = ax.bar(sentiments, counts, color=bar_colors, edgecolor="black", alpha=0.8)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    
    return fig


def create_confidence_distribution_chart(
    confidences: List[float], title: str = "Prediction Confidence Distribution"
) -> plt.Figure:
    """
    Create a histogram showing the distribution of model confidence scores.
    
    Args:
        confidences: List of confidence values [0, 1]
        title: Chart title
        
    Returns:
        matplotlib.figure.Figure: The chart figure
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    ax.hist(
        confidences,
        bins=20,
        color="#339af0",
        edgecolor="black",
        alpha=0.7,
    )
    
    ax.axvline(
        np.mean(confidences),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {np.mean(confidences):.3f}",
    )
    
    ax.set_xlabel("Confidence Score", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    
    return fig


def create_aspect_sentiment_chart(
    aspect_stats: Dict[str, Dict[str, int]], title: str = "Aspect-Based Sentiment"
) -> plt.Figure:
    """
    Create a grouped bar chart showing sentiment by aspect.
    
    Args:
        aspect_stats: Dict of aspect -> {sentiment: count}
        title: Chart title
        
    Returns:
        matplotlib.figure.Figure: The chart figure
    """
    if not aspect_stats:
        # Return empty figure if no data
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No aspect data available", ha="center", va="center")
        ax.axis("off")
        return fig
    
    df = pd.DataFrame(aspect_stats).T.fillna(0)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(df))
    width = 0.25
    
    colors = {"Positive": "#51cf66", "Neutral": "#339af0", "Negative": "#ff6b6b"}
    
    for i, sentiment in enumerate(["Negative", "Neutral", "Positive"]):
        if sentiment in df.columns:
            ax.bar(
                x + i * width,
                df[sentiment],
                width,
                label=sentiment,
                color=colors[sentiment],
                edgecolor="black",
                alpha=0.8,
            )
    
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels(df.index, rotation=45, ha="right")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    
    fig.tight_layout()
    return fig


def create_sentiment_vs_confidence_chart(
    sentiments: List[str], confidences: List[float],
    title: str = "Sentiment vs Confidence"
) -> plt.Figure:
    """
    Create a box plot showing confidence distribution by sentiment.
    
    Args:
        sentiments: List of sentiment labels
        confidences: List of confidence scores
        title: Chart title
        
    Returns:
        matplotlib.figure.Figure: The chart figure
    """
    df = pd.DataFrame({"Sentiment": sentiments, "Confidence": confidences})
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sentiment_order = ["Negative", "Neutral", "Positive"]
    df_sorted = df.sort_values("Sentiment", key=lambda x: x.map(
        {s: i for i, s in enumerate(sentiment_order)}
    ))
    
    box_colors = {"Negative": "#ff6b6b", "Neutral": "#339af0", "Positive": "#51cf66"}
    
    bp = ax.boxplot(
        [df[df["Sentiment"] == s]["Confidence"].values for s in sentiment_order],
        labels=sentiment_order,
        patch_artist=True,
    )
    
    for patch, sentiment in zip(bp["boxes"], sentiment_order):
        patch.set_facecolor(box_colors[sentiment])
        patch.set_alpha(0.7)
    
    ax.set_ylabel("Confidence Score", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    
    return fig


def create_probability_heatmap(
    predictions: List[Dict[str, float]],
    max_items: int = 20,
    title: str = "Prediction Probabilities"
) -> plt.Figure:
    """
    Create a heatmap of class probabilities across predictions.
    
    Args:
        predictions: List of prediction dicts with negative_prob, neutral_prob, positive_prob
        max_items: Maximum number of predictions to show (limits heatmap size)
        title: Chart title
        
    Returns:
        matplotlib.figure.Figure: The chart figure
    """
    # Limit to max_items for readability
    predictions = predictions[:max_items]
    
    probs = np.array([
        [p["negative_prob"], p["neutral_prob"], p["positive_prob"]]
        for p in predictions
    ])
    
    fig, ax = plt.subplots(figsize=(8, max(5, len(predictions) * 0.3)))
    
    im = ax.imshow(probs, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Negative", "Neutral", "Positive"])
    ax.set_yticks(range(len(predictions)))
    ax.set_yticklabels([f"Review {i+1}" for i in range(len(predictions))])
    
    ax.set_title(title, fontsize=14, fontweight="bold")
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Probability", fontsize=11)
    
    # Add text annotations
    for i in range(len(predictions)):
        for j in range(3):
            text = ax.text(
                j, i,
                f"{probs[i, j]:.2f}",
                ha="center", va="center",
                color="black" if probs[i, j] < 0.5 else "white",
                fontsize=9,
                fontweight="bold"
            )
    
    fig.tight_layout()
    return fig


def create_batch_results_table(
    results: List[Dict[str, any]],
    max_rows: Optional[int] = None
) -> pd.DataFrame:
    """
    Create a DataFrame summarizing batch analysis results.
    
    Args:
        results: List of prediction results
        max_rows: Maximum rows to display (for very large batches)
        
    Returns:
        pd.DataFrame: Summary table
    """
    data = []
    
    for i, result in enumerate(results[:max_rows] if max_rows else results):
        text_preview = (result.get("text", "")[:50] + "...") if "text" in result else ""
        
        data.append({
            "Review #": i + 1,
            "Text Preview": text_preview,
            "Sentiment": result.get("sentiment", "N/A"),
            "Confidence": f"{result.get('confidence', 0):.3f}",
            "Negative %": f"{result.get('negative_prob', 0)*100:.1f}%",
            "Neutral %": f"{result.get('neutral_prob', 0)*100:.1f}%",
            "Positive %": f"{result.get('positive_prob', 0)*100:.1f}%",
        })
    
    return pd.DataFrame(data)


def create_sentiment_summary_stats(
    sentiments: List[str], confidences: List[float]
) -> Dict[str, any]:
    """
    Create summary statistics for sentiment analysis results.
    
    Args:
        sentiments: List of sentiment labels
        confidences: List of confidence scores
        
    Returns:
        dict: Summary statistics
    """
    sentiment_counts = pd.Series(sentiments).value_counts().to_dict()
    
    return {
        "total_reviews": len(sentiments),
        "sentiment_counts": sentiment_counts,
        "avg_confidence": np.mean(confidences),
        "min_confidence": np.min(confidences),
        "max_confidence": np.max(confidences),
        "std_confidence": np.std(confidences),
        "positive_rate": sentiment_counts.get("Positive", 0) / len(sentiments) * 100,
        "negative_rate": sentiment_counts.get("Negative", 0) / len(sentiments) * 100,
        "neutral_rate": sentiment_counts.get("Neutral", 0) / len(sentiments) * 100,
    }
