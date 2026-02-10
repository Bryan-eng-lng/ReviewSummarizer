import gradio as gr
import pandas as pd
from transformers import pipeline
from collections import Counter

# Load models
print("Loading sentiment model...")
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment"
)

print("Loading summarization model...")
summary_pipeline = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

LABEL_MAP = {
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive"
}

def analyze_reviews(file):
    if file is None:
        return "Please upload a CSV file.", "", "", "", ""
    
    try:
        df = pd.read_csv(file.name)
        df.columns = df.columns.str.strip()
        
        # Find review column
        if "review_text" in df.columns:
            text_col = "review_text"
        elif "Text" in df.columns:
            text_col = "Text"
        elif "a-size-base 3" in df.columns:
            text_col = "a-size-base 3"
        else:
            # Try to find any text-like column
            text_cols = [col for col in df.columns if df[col].dtype == 'object']
            if text_cols:
                text_col = text_cols[0]
            else:
                return "Error: Could not find review column. Please use 'review_text' as column name.", "", "", "", ""
        
        reviews = (
            df[text_col]
            .dropna()
            .astype(str)
            .str.strip()
            .tolist()
        )
        
        if len(reviews) == 0:
            return "No reviews found in the file.", "", "", "", ""
        
        # Limit reviews for faster processing on free tier
        reviews = reviews[:50]
        
        # Sentiment analysis
        sentiment_results = sentiment_pipeline(reviews)
        sentiments = [LABEL_MAP[r["label"]] for r in sentiment_results]
        
        counts = Counter(sentiments)
        total = len(sentiments)
        
        pos = round(counts["positive"] / total * 100, 1)
        neg = round(counts["negative"] / total * 100, 1)
        neu = round(counts["neutral"] / total * 100, 1)
        
        # Get reviews by sentiment for summary
        positive_reviews = [r for r, s in zip(reviews, sentiments) if s == "positive"]
        negative_reviews = [r for r, s in zip(reviews, sentiments) if s == "negative"]
        
        # Generate summaries
        summary_parts = []
        
        if positive_reviews:
            pos_text = " ".join(positive_reviews[:5])[:1024]
            if len(pos_text) > 50:
                pos_summary = summary_pipeline(pos_text, max_length=60, min_length=20, do_sample=False)[0]["summary_text"]
                summary_parts.append(f"Positive: {pos_summary}")
        
        if negative_reviews:
            neg_text = " ".join(negative_reviews[:5])[:1024]
            if len(neg_text) > 50:
                neg_summary = summary_pipeline(neg_text, max_length=60, min_length=20, do_sample=False)[0]["summary_text"]
                summary_parts.append(f"Negative: {neg_summary}")
        
        final_summary = "\n\n".join(summary_parts) if summary_parts else "Not enough text for summary."
        
        # Overall sentiment
        if pos > neg:
            overall = "✅ Overall: POSITIVE"
        elif neg > pos:
            overall = "❌ Overall: NEGATIVE"
        else:
            overall = "➖ Overall: MIXED"
        
        return (
            f"📊 Analyzed {total} reviews",
            f"👍 Positive: {pos}%",
            f"👎 Negative: {neg}%",
            f"😐 Neutral: {neu}%\n\n{overall}",
            final_summary
        )
        
    except Exception as e:
        return f"Error: {str(e)}", "", "", "", ""

# Gradio Interface
demo = gr.Interface(
    fn=analyze_reviews,
    inputs=gr.File(label="Upload CSV with reviews", file_types=[".csv"]),
    outputs=[
        gr.Textbox(label="Reviews Count"),
        gr.Textbox(label="Positive %"),
        gr.Textbox(label="Negative %"),
        gr.Textbox(label="Neutral % & Overall"),
        gr.Textbox(label="Summary", lines=5)
    ],
    title="🛒 Amazon Review Summarizer",
    description="Upload a CSV file with Amazon reviews to get sentiment analysis and AI-generated summary.\n\nThe CSV should have a column named 'review_text' or 'Text' containing the reviews.",
    examples=[],
    allow_flagging="never"
)

print("App ready!")
demo.launch(server_name="0.0.0.0", server_port=7860)
