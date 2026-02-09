import pandas as pd
from transformers import pipeline
from collections import Counter

# Sentiment model
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment"
)

# Summarization model (THIS IS THE KEY UPGRADE)
summary_pipeline = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

LABEL_MAP = {
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive"
}


def analyze_reviews(df):
    df.columns = df.columns.str.strip()

    if "review_text" in df.columns:
        text_col = "review_text"
    elif "a-size-base 3" in df.columns:
        text_col = "a-size-base 3"
    else:
        raise ValueError(
            "Review column not found. Please rename your review column to 'review_text'.")
    


        


    

    reviews = (
        df[text_col]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )


    sentiment_results = sentiment_pipeline(reviews)
    sentiments = [LABEL_MAP[r["label"]] for r in sentiment_results]

    counts = Counter(sentiments)
    total = len(sentiments)

    pos = round(counts["positive"] / total * 100, 1)
    neg = round(counts["negative"] / total * 100, 1)
    neu = round(counts["neutral"] / total * 100, 1)

    
    positive_reviews = [r for r, s in zip(reviews, sentiments) if s == "positive"]
    negative_reviews = [r for r, s in zip(reviews, sentiments) if s == "negative"]

    pos_text = " ".join(positive_reviews[:5])
    neg_text = " ".join(negative_reviews[:5])

    summary_parts = []

    if pos_text:
        summary_parts.append(
            summary_pipeline(pos_text, max_length=60, min_length=30, do_sample=False)[0]["summary_text"]
        )

    if neg_text:
        summary_parts.append(
            summary_pipeline(neg_text, max_length=60, min_length=30, do_sample=False)[0]["summary_text"]
        )

    final_summary = " However, ".join(summary_parts)

    return {
        "count": total,
        "pos": pos,
        "neg": neg,
        "neu": neu,
        "summary": final_summary
    }












