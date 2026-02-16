---
title: Reviews Summarizer
emoji: 📊
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# Reviews Summarizer

AI-powered tool that analyzes product reviews using NLP models.

## Features

- **Sentiment Analysis** - Classifies reviews as Positive, Negative, or Neutral
- **AI Summarization** - Generates summaries of customer opinions
- **Sample Reviews** - Shows representative reviews from each category
- **AI Chatbot** - Ask questions about the analyzed reviews

## Models

- **Sentiment:** `nlptown/bert-base-multilingual-uncased-sentiment` (trained on product reviews)
- **Summarization:** `facebook/bart-large-cnn`
- **Chatbot:** `google/flan-t5-base` (instruction-following model)

## How It Works

1. Upload CSV with `review_text` or `Text` column
2. Reviews are classified by predicted star ratings:
   - 1-2 stars → Negative
   - 3 stars → Neutral
   - 4-5 stars → Positive
3. AI generates summaries of feedback
4. Sample reviews displayed

## Quick Start

Download `example_reviews.csv` from Files to test.

## Tech Stack

Python, Transformers, Gradio
