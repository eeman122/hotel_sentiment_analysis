"""
Streamlit Dashboard for Hotel Review Sentiment Analysis

A production-ready multi-page dashboard that:
- Performs single and batch sentiment analysis
- Displays sentiment intensity and aspect-based insights
- Provides interactive EDA visualizations
- Shows model information and inference metrics

Usage:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
import json

# Import utility modules
from utils import (
    load_model_and_tokenizer,
    get_device_info,
    predict_sentiment,
    batch_predict_sentiment,
    assess_sentiment_intensity,
    analyze_aspects,
    batch_analyze_aspects,
    get_aspect_statistics,
    get_aspect_list,
)
from utils.eda_visualizations import (
    create_sentiment_distribution_chart,
    create_confidence_distribution_chart,
    create_aspect_sentiment_chart,
    create_sentiment_vs_confidence_chart,
    create_probability_heatmap,
    create_batch_results_table,
    create_sentiment_summary_stats,
)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Hotel Review Sentiment Analysis",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown(
    """
    <style>
    .main {
        padding: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .sentiment-positive {
        color: #51cf66;
        font-weight: bold;
    }
    .sentiment-negative {
        color: #ff6b6b;
        font-weight: bold;
    }
    .sentiment-neutral {
        color: #339af0;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

@st.cache_resource
def load_cached_model():
    """Cache the model to avoid reloading on every interaction."""
    return load_model_and_tokenizer()


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def format_sentiment_badge(sentiment: str) -> str:
    """Create a colored sentiment badge."""
    colors = {
        "Positive": "#51cf66",
        "Negative": "#ff6b6b",
        "Neutral": "#339af0"
    }
    color = colors.get(sentiment, "#999999")
    return f"<span style='background-color: {color}; color: white; padding: 0.3rem 0.6rem; border-radius: 0.3rem; font-weight: bold;'>{sentiment}</span>"


def display_single_prediction(prediction: Dict) -> None:
    """Display a formatted single prediction result."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Sentiment",
            prediction["sentiment"],
            help="Predicted sentiment class"
        )
    
    with col2:
        st.metric(
            "Confidence",
            f"{prediction['confidence']:.1%}",
            help="Model confidence in prediction"
        )
    
    with col3:
        intensity = assess_sentiment_intensity(
            prediction["sentiment"],
            prediction["confidence"]
        )
        st.metric("Intensity", intensity, help="Strength of sentiment")
    
    with col4:
        st.metric(
            "Positive Prob",
            f"{prediction['positive_prob']:.1%}",
            help="Probability of positive sentiment"
        )
    
    # Probability distribution
    st.markdown("**Class Probabilities**")
    prob_df = pd.DataFrame({
        "Class": ["Negative", "Neutral", "Positive"],
        "Probability": [
            prediction["negative_prob"],
            prediction["neutral_prob"],
            prediction["positive_prob"]
        ]
    })
    
    col1, col2 = st.columns([3, 1])
    with col1:
        st.bar_chart(prob_df.set_index("Class"))
    
    with col2:
        st.dataframe(prob_df.round(3), use_container_width=True)


# ============================================================================
# PAGE 1: SINGLE REVIEW ANALYSIS
# ============================================================================

def page_single_analysis():
    """Single review sentiment analysis page."""
    st.header("🔍 Single Review Analysis")
    
    st.markdown(
        "Analyze the sentiment of a single hotel review. Get predictions, confidence scores, "
        "sentiment intensity assessment, and aspect-based insights."
    )
    
    st.divider()
    
    # Input section
    col1, col2 = st.columns([3, 1])
    
    with col1:
        review_text = st.text_area(
            "Enter review text:",
            placeholder="Enter a hotel review here...",
            height=150,
            key="single_review_input"
        )
    
    with col2:
        st.write("**Sample Reviews:**")
        sample_reviews = [
            "Amazing hotel! Great service and clean rooms.",
            "Terrible experience. Staff was rude.",
            "Average. Nothing special.",
        ]
        for i, sample in enumerate(sample_reviews):
            if st.button(f"Sample {i+1}", key=f"sample_{i}"):
                review_text = sample
    
    st.divider()
    
    # Analysis
    if st.button("Analyze Sentiment", type="primary", use_container_width=True):
        if not review_text.strip():
            st.error("Please enter a review to analyze.")
        else:
            with st.spinner("Analyzing sentiment..."):
                # Get prediction
                prediction = predict_sentiment(review_text)
                
                # Display results
                st.success("Analysis complete!")
                
                st.subheader("Sentiment Prediction")
                display_single_prediction(prediction)
                
                # Aspect analysis
                st.subheader("Aspect-Based Sentiment Analysis")
                aspects = analyze_aspects(review_text)
                
                if aspects:
                    aspect_df = pd.DataFrame([
                        {
                            "Aspect": aspect,
                            "Sentiment": info["sentiment"],
                            "Confidence": f"{info['confidence']:.1%}"
                        }
                        for aspect, info in aspects.items()
                    ])
                    st.dataframe(aspect_df, use_container_width=True)
                else:
                    st.info("No specific aspects detected in this review.")
                
                # Interpretation
                st.subheader("Interpretation")
                sentiment = prediction["sentiment"]
                confidence = prediction["confidence"]
                intensity = assess_sentiment_intensity(sentiment, confidence)
                
                if sentiment == "Positive":
                    emoji = "😊"
                    message = f"The review expresses **{intensity}** sentiment. "
                    message += f"The model is {confidence:.0%} confident in this prediction."
                elif sentiment == "Negative":
                    emoji = "😞"
                    message = f"The review expresses **{intensity}** sentiment. "
                    message += f"The model is {confidence:.0%} confident in this prediction."
                else:
                    emoji = "😐"
                    message = f"The review is **{intensity}**. "
                    message += f"The model is {confidence:.0%} confident in this prediction."
                
                st.info(f"{emoji} {message}")


# ============================================================================
# PAGE 2: BATCH ANALYSIS
# ============================================================================

def page_batch_analysis():
    """Batch review sentiment analysis page."""
    st.header("📊 Batch Review Analysis")
    
    st.markdown(
        "Analyze multiple hotel reviews at once. Upload a CSV or paste reviews, "
        "and get detailed sentiment analysis with visualizations."
    )
    
    st.divider()
    
    # Input method selection
    input_method = st.radio(
        "How would you like to provide reviews?",
        ["📄 Upload CSV", "📝 Paste Text", "🔢 Enter Manually"],
        horizontal=True
    )
    
    reviews = []
    
    if input_method == "📄 Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload CSV file with reviews",
            type="csv",
            help="CSV should have a 'text' or 'review' column"
        )
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            
            # Try to find review column
            review_col = None
            for col_name in ["text", "review", "comment", "content"]:
                if col_name in df.columns:
                    review_col = col_name
                    break
            
            if review_col:
                reviews = df[review_col].dropna().tolist()
                st.success(f"Loaded {len(reviews)} reviews from CSV")
                st.dataframe(df.head(), use_container_width=True)
            else:
                st.error(
                    f"Could not find review column. Available columns: {df.columns.tolist()}"
                )
    
    elif input_method == "📝 Paste Text":
        text_input = st.text_area(
            "Paste reviews (one per line):",
            height=200,
            placeholder="Great hotel!\nBad experience...\n..."
        )
        if text_input:
            reviews = [r.strip() for r in text_input.split("\n") if r.strip()]
            st.success(f"Parsed {len(reviews)} reviews from text")
    
    else:  # Enter manually
        col1, col2 = st.columns([3, 1])
        with col1:
            num_reviews = st.number_input(
                "Number of reviews to enter:",
                min_value=1,
                max_value=10,
                value=3
            )
        
        reviews = []
        for i in range(num_reviews):
            review = st.text_area(
                f"Review {i+1}:",
                key=f"manual_review_{i}",
                height=80
            )
            if review.strip():
                reviews.append(review)
    
    st.divider()
    
    # Analysis button
    if st.button("Analyze All Reviews", type="primary", use_container_width=True):
        if not reviews:
            st.error("Please provide at least one review to analyze.")
        else:
            with st.spinner(f"Analyzing {len(reviews)} reviews..."):
                # Perform batch analysis
                predictions = batch_predict_sentiment(reviews)
                
                # Extract data for visualizations
                sentiments = [p["sentiment"] for p in predictions]
                confidences = [p["confidence"] for p in predictions]
                
                # Aspect analysis
                aspects_list = batch_analyze_aspects(reviews)
                aspect_stats = get_aspect_statistics(aspects_list)
                
                # Display results
                st.success(f"Analysis complete! Processed {len(reviews)} reviews.")
                
                # Summary statistics
                st.subheader("Summary Statistics")
                stats = create_sentiment_summary_stats(sentiments, confidences)
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Reviews", stats["total_reviews"])
                with col2:
                    st.metric(
                        "Avg Confidence",
                        f"{stats['avg_confidence']:.1%}",
                        help=f"Range: {stats['min_confidence']:.1%} - {stats['max_confidence']:.1%}"
                    )
                with col3:
                    sentiment_counts = stats["sentiment_counts"]
                    positive_count = sentiment_counts.get("Positive", 0)
                    st.metric("Positive Reviews", f"{positive_count} ({stats['positive_rate']:.0f}%)")
                with col4:
                    negative_count = sentiment_counts.get("Negative", 0)
                    st.metric("Negative Reviews", f"{negative_count} ({stats['negative_rate']:.0f}%)")
                
                st.divider()
                
                # Visualizations
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Sentiment Distribution")
                    fig = create_sentiment_distribution_chart(stats["sentiment_counts"])
                    st.pyplot(fig)
                
                with col2:
                    st.subheader("Confidence Scores")
                    fig = create_confidence_distribution_chart(confidences)
                    st.pyplot(fig)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Sentiment vs Confidence")
                    fig = create_sentiment_vs_confidence_chart(sentiments, confidences)
                    st.pyplot(fig)
                
                with col2:
                    if aspect_stats:
                        st.subheader("Aspect-Based Sentiment")
                        fig = create_aspect_sentiment_chart(aspect_stats)
                        st.pyplot(fig)
                    else:
                        st.info("No aspects detected in reviews.")
                
                # Detailed results table
                st.subheader("Detailed Results")
                
                results_with_text = [
                    {**p, "text": r[:50] + ("..." if len(r) > 50 else "")}
                    for p, r in zip(predictions, reviews)
                ]
                results_table = create_batch_results_table(results_with_text)
                st.dataframe(results_table, use_container_width=True)
                
                # Probability heatmap
                st.subheader("Prediction Probabilities")
                fig = create_probability_heatmap(predictions, max_items=20)
                st.pyplot(fig)
                
                # Download results
                st.divider()
                st.subheader("Export Results")
                
                export_df = pd.DataFrame([
                    {
                        "Review": r[:100],
                        "Sentiment": p["sentiment"],
                        "Confidence": f"{p['confidence']:.3f}",
                        "Intensity": assess_sentiment_intensity(p["sentiment"], p["confidence"]),
                        "Negative_Prob": f"{p['negative_prob']:.3f}",
                        "Neutral_Prob": f"{p['neutral_prob']:.3f}",
                        "Positive_Prob": f"{p['positive_prob']:.3f}",
                    }
                    for p, r in zip(predictions, reviews)
                ])
                
                csv = export_df.to_csv(index=False)
                st.download_button(
                    label="Download Results as CSV",
                    data=csv,
                    file_name="sentiment_analysis_results.csv",
                    mime="text/csv"
                )
                
                json_data = export_df.to_json(orient="records", indent=2)
                st.download_button(
                    label="Download Results as JSON",
                    data=json_data,
                    file_name="sentiment_analysis_results.json",
                    mime="application/json"
                )


# ============================================================================
# PAGE 3: EXPLORATORY DATA ANALYSIS
# ============================================================================

def page_eda():
    """EDA and visualizations page."""
    st.header("📈 Exploratory Data Analysis")
    
    st.markdown(
        "Interactive visualizations and statistical summaries from the training dataset. "
        "Load your own data or use sample datasets to explore sentiment patterns."
    )
    
    st.divider()
    
    # Data loading
    st.subheader("Load Dataset")
    
    data_source = st.radio(
        "Data source:",
        ["📊 Generate Sample Data", "📁 Upload Your Data"],
        horizontal=True
    )
    
    df = None
    
    if data_source == "📊 Generate Sample Data":
        st.info("Generating sample sentiment data for demonstration...")
        
        np.random.seed(42)
        n_reviews = st.slider("Number of sample reviews:", 50, 500, 200)
        
        sentiments = np.random.choice(
            ["Positive", "Neutral", "Negative"],
            n_reviews,
            p=[0.5, 0.2, 0.3]
        )
        confidences = np.random.beta(8, 2, n_reviews)
        
        # Generate sample reviews
        sample_templates = {
            "Positive": [
                "Amazing hotel! Highly recommend.",
                "Great stay, wonderful service.",
                "Perfect! Would come again.",
                "Excellent rooms and friendly staff.",
            ],
            "Negative": [
                "Terrible experience, do not recommend.",
                "Dirty rooms and bad service.",
                "Waste of money, very disappointed.",
                "Rude staff and poor facilities.",
            ],
            "Neutral": [
                "Average hotel, nothing special.",
                "It was okay, could be better.",
                "Decent stay, some issues.",
                "Not bad but not great either.",
            ]
        }
        
        reviews = [
            np.random.choice(sample_templates[s]) for s in sentiments
        ]
        
        df = pd.DataFrame({
            "review": reviews,
            "sentiment": sentiments,
            "confidence": confidences,
        })
        
        st.success(f"Generated {n_reviews} sample reviews")
    
    else:
        uploaded_file = st.file_uploader(
            "Upload CSV with reviews and sentiment data",
            type="csv"
        )
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.success(f"Loaded {len(df)} reviews")
            st.dataframe(df.head(), use_container_width=True)
    
    if df is not None and len(df) > 0:
        st.divider()
        
        # Get sentiment column
        sentiment_col = None
        for col in ["sentiment", "label", "class"]:
            if col in df.columns:
                sentiment_col = col
                break
        
        if sentiment_col:
            st.subheader("Dataset Overview")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Reviews", len(df))
            with col2:
                unique_sentiments = df[sentiment_col].nunique()
                st.metric("Sentiment Classes", unique_sentiments)
            with col3:
                st.metric("Features", df.shape[1])
            
            st.divider()
            
            # Visualization selection
            viz_options = [
                "Sentiment Distribution",
                "Sample Reviews",
                "Statistics",
            ]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("Distribution", use_container_width=True):
                    st.subheader("Sentiment Distribution")
                    sentiment_counts = df[sentiment_col].value_counts().to_dict()
                    fig = create_sentiment_distribution_chart(sentiment_counts)
                    st.pyplot(fig)
            
            with col2:
                if st.button("Statistics", use_container_width=True):
                    st.subheader("Dataset Statistics")
                    st.dataframe(df.describe(), use_container_width=True)
            
            with col3:
                if st.button("Sample Data", use_container_width=True):
                    st.subheader("Sample Reviews")
                    st.dataframe(df.head(10), use_container_width=True)
        
        else:
            st.warning("Could not find sentiment column in uploaded data.")


# ============================================================================
# PAGE 4: MODEL INFORMATION
# ============================================================================

def page_model_info():
    """Model information and metrics page."""
    st.header("⚙️ Model Information")
    
    st.markdown(
        "Details about the trained sentiment classification model, including architecture, "
        "training configuration, and inference metrics."
    )
    
    st.divider()
    
    # Device information
    st.subheader("System Information")
    
    device_info = get_device_info()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Device Type", device_info["device_type"].upper())
    with col2:
        st.metric("Device Name", device_info["device_name"])
    with col3:
        st.metric("Framework", "PyTorch + Transformers")
    
    st.divider()
    
    # Model architecture
    st.subheader("Model Architecture")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Base Model:**")
        st.code("distilbert-base-uncased", language="text")
        
        st.write("**Model Size:**")
        st.code("66M parameters (lightweight)", language="text")
        
        st.write("**Task:**")
        st.code("3-Class Sentiment Classification", language="text")
    
    with col2:
        st.write("**Classes:**")
        st.code("• Negative (1-2 stars)\n• Neutral (3 stars)\n• Positive (4-5 stars)", language="text")
        
        st.write("**Max Sequence Length:**")
        st.code("128 tokens", language="text")
        
        st.write("**Training Data:**")
        st.code("Yelp Hotel Reviews (5000 train, 1000 test)", language="text")
    
    st.divider()
    
    # Training configuration
    st.subheader("Training Configuration")
    
    training_config = {
        "Epochs": "1",
        "Batch Size": "16",
        "Learning Rate": "2e-5",
        "Optimizer": "AdamW",
        "Scheduler": "Linear with warmup",
        "Eval Strategy": "Steps",
        "Save Strategy": "Steps",
    }
    
    config_df = pd.DataFrame(
        list(training_config.items()),
        columns=["Parameter", "Value"]
    )
    st.dataframe(config_df, use_container_width=True)
    
    st.divider()
    
    # Expected metrics
    st.subheader("Expected Performance Metrics")
    
    metrics = {
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        "Value": ["~0.85-0.90", "~0.85-0.90", "~0.85-0.90", "~0.85-0.90", "~0.90+"],
        "Notes": [
            "Overall correctness",
            "Positive prediction accuracy",
            "Positive class recovery",
            "Harmonic mean of precision & recall",
            "Multi-class AUC score"
        ]
    }
    
    metrics_df = pd.DataFrame(metrics)
    st.dataframe(metrics_df, use_container_width=True)
    
    st.divider()
    
    # Key features
    st.subheader("Key Features")
    
    features = """
    ✅ **Fast Inference**: DistilBERT is 40% smaller and 60% faster than BERT
    
    ✅ **Multi-class Classification**: Handles 3 sentiment classes with fine-grained intensity levels
    
    ✅ **Confidence Scores**: Returns probability distributions for all classes
    
    ✅ **Aspect-Based Analysis**: Identifies key aspects mentioned in reviews
    
    ✅ **Batch Processing**: Efficient processing of multiple reviews at once
    
    ✅ **GPU/MPS Support**: Leverages Metal Performance Shaders on Mac for faster inference
    
    ✅ **Production Ready**: Fully encapsulated with error handling and caching
    """
    
    st.markdown(features)
    
    st.divider()
    
    # Model location
    st.subheader("Model Location")
    
    model_path = Path(__file__).parent / "models" / "sentiment_classifier_final"
    st.code(f"Local Path: {model_path}", language="text")
    
    st.info(
        "The model is stored locally and loaded with caching to optimize performance. "
        "First inference may take slightly longer as the model is loaded into memory."
    )
    
    st.divider()
    
    # Usage tips
    st.subheader("Usage Tips")
    
    tips = """
    1. **Single Reviews**: Use the 'Single Review Analysis' tab for detailed inspection of individual predictions
    
    2. **Batch Processing**: For analyzing 10+ reviews, use 'Batch Review Analysis' for better insights
    
    3. **Confidence Interpretation**:
       - > 90%: Very confident prediction
       - 75-90%: Confident prediction
       - < 75%: Less certain, review may be ambiguous
    
    4. **Aspect Analysis**: Reviews must mention specific aspects (service, room, etc.) for aspect detection
    
    5. **Text Quality**: Clean, properly formatted text works best. The model handles:
       - Misspellings and informal language
       - Sarcasm (may affect accuracy)
       - Mixed sentiments (classifies overall sentiment)
    """
    
    st.markdown(tips)


# ============================================================================
# MAIN APP LAYOUT WITH NAVIGATION
# ============================================================================

def main():
    """Main app with sidebar navigation."""
    
    # Sidebar navigation
    with st.sidebar:
        st.title("🏨 Hotel Review Sentiment")
        st.markdown("---")
        
        page = st.radio(
            "Navigation",
            [
                "🔍 Single Analysis",
                "📊 Batch Analysis",
                "📈 EDA Dashboard",
                "⚙️ Model Info",
            ],
        )
        
        st.markdown("---")
        
        st.subheader("Quick Settings")
        
        show_dev_info = st.checkbox("Show Developer Info", value=False)
        
        if show_dev_info:
            st.markdown("**System Info:**")
            device_info = get_device_info()
            st.code(
                f"Device: {device_info['device_name']}\nType: {device_info['device_type']}",
                language="text"
            )
        
        st.markdown("---")
        st.markdown(
            "**About**\n\n"
            "Production-ready sentiment analysis dashboard using fine-tuned DistilBERT.\n\n"
            "Built with Streamlit & Transformers"
        )
    
    # Page routing
    if page == "🔍 Single Analysis":
        page_single_analysis()
    elif page == "📊 Batch Analysis":
        page_batch_analysis()
    elif page == "📈 EDA Dashboard":
        page_eda()
    elif page == "⚙️ Model Info":
        page_model_info()


if __name__ == "__main__":
    main()
