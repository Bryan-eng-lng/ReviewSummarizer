import gradio as gr
import pandas as pd
from transformers import pipeline
from collections import Counter

# Load models
print("Loading sentiment model...")
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

print("Loading summarization model...")
summary_pipeline = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

print("Loading chatbot model...")
chat_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-small"
)

# Store analysis context for chatbot
analysis_context = {"data": None}

def map_star_to_sentiment(label):
    stars = int(label.split()[0])
    if stars <= 2:
        return "negative"
    elif stars == 3:
        return "neutral"
    else:
        return "positive"

def analyze_reviews(file):
    if file is None:
        return "Please upload a CSV file.", "", "", ""
    
    try:
        df = pd.read_csv(file.name)
        df.columns = df.columns.str.strip()
        
        if "review_text" in df.columns:
            text_col = "review_text"
        elif "Text" in df.columns:
            text_col = "Text"
        elif "a-size-base 3" in df.columns:
            text_col = "a-size-base 3"
        else:
            text_cols = [col for col in df.columns if df[col].dtype == 'object']
            if text_cols:
                text_col = text_cols[0]
            else:
                return "Error: Could not find review column.", "", "", ""
        
        reviews = df[text_col].dropna().astype(str).str.strip().tolist()
        
        if len(reviews) == 0:
            return "No reviews found.", "", "", ""
        
        reviews = reviews[:50]
        
        sentiment_results = sentiment_pipeline(reviews)
        sentiments = [map_star_to_sentiment(r["label"]) for r in sentiment_results]
        
        counts = Counter(sentiments)
        total = len(sentiments)
        
        pos = round(counts["positive"] / total * 100, 1)
        neg = round(counts["negative"] / total * 100, 1)
        neu = round(counts["neutral"] / total * 100, 1)
        
        positive_reviews = [r for r, s in zip(reviews, sentiments) if s == "positive"]
        negative_reviews = [r for r, s in zip(reviews, sentiments) if s == "negative"]
        neutral_reviews = [r for r, s in zip(reviews, sentiments) if s == "neutral"]
        
        # Generate summaries
        pos_summary = ""
        neg_summary = ""
        
        if positive_reviews:
            pos_text = " ".join(positive_reviews[:8])[:1500]
            if len(pos_text) > 50:
                pos_summary = summary_pipeline(pos_text, max_length=120, min_length=40, do_sample=False)[0]["summary_text"]
        
        if negative_reviews:
            neg_text = " ".join(negative_reviews[:8])[:1500]
            if len(neg_text) > 50:
                neg_summary = summary_pipeline(neg_text, max_length=120, min_length=40, do_sample=False)[0]["summary_text"]
        
        summary_parts = []
        if pos_summary:
            summary_parts.append(f"✅ POSITIVE: {pos_summary}")
        if neg_summary:
            summary_parts.append(f"❌ NEGATIVE: {neg_summary}")
        if neutral_reviews:
            summary_parts.append(f"➖ NEUTRAL: {len(neutral_reviews)} mixed reviews.")
        
        final_summary = "\n\n".join(summary_parts) if summary_parts else "Not enough text."
        
        if pos > neg + 10:
            overall = "STRONGLY POSITIVE"
        elif pos > neg:
            overall = "POSITIVE"
        elif neg > pos + 10:
            overall = "STRONGLY NEGATIVE"
        elif neg > pos:
            overall = "NEGATIVE"
        else:
            overall = "MIXED"
        
        pos_samples = "\n\n".join([f"⭐ \"{r[:150]}\"" for r in positive_reviews[:3]]) or "None"
        neg_samples = "\n\n".join([f"👎 \"{r[:150]}\"" for r in negative_reviews[:3]]) or "None"
        
        stats = f"""📊 RESULTS\n━━━━━━━━━━━━━━━━━━━━\n📝 Total: {total} reviews\n\n👍 Positive: {pos}%\n👎 Negative: {neg}%\n😐 Neutral: {neu}%\n\n🎯 Overall: {overall}"""
        
        # Store context for chatbot
        analysis_context["data"] = {
            "total": total,
            "positive_pct": pos,
            "negative_pct": neg,
            "neutral_pct": neu,
            "overall": overall,
            "pos_summary": pos_summary,
            "neg_summary": neg_summary,
            "positive_reviews": positive_reviews[:5],
            "negative_reviews": negative_reviews[:5],
            "neutral_reviews": neutral_reviews[:3]
        }
        
        return stats, final_summary, pos_samples, neg_samples
        
    except Exception as e:
        return f"Error: {str(e)}", "", "", ""

def chat_with_reviews(message, history):
    if analysis_context["data"] is None:
        return "Please analyze reviews first by uploading a CSV file above."
    
    ctx = analysis_context["data"]
    
    # Build context for the model
    context = f"""Product Review Analysis:
- Total reviews: {ctx['total']}
- Positive: {ctx['positive_pct']}%
- Negative: {ctx['negative_pct']}%
- Neutral: {ctx['neutral_pct']}%
- Overall sentiment: {ctx['overall']}
- What customers like: {ctx['pos_summary']}
- What customers dislike: {ctx['neg_summary']}
- Sample positive reviews: {'; '.join(ctx['positive_reviews'][:2])}
- Sample negative reviews: {'; '.join(ctx['negative_reviews'][:2])}"""
    
    prompt = f"""Based on this product review analysis:
{context}

Answer this question helpfully and concisely: {message}"""
    
    try:
        response = chat_pipeline(prompt, max_length=200, do_sample=False)[0]["generated_text"]
        return response
    except Exception as e:
        return f"Error generating response: {str(e)}"

# Build UI with Gradio Blocks
with gr.Blocks(title="Reviews Summarizer") as demo:
    gr.Markdown("# 📊 Reviews Summarizer")
    gr.Markdown("Upload CSV → Analyze → Chat with AI about the reviews")
    
    with gr.Tab("📁 Analyze Reviews"):
        file_input = gr.File(label="Upload CSV", file_types=[".csv"])
        analyze_btn = gr.Button("Analyze", variant="primary")
        
        with gr.Row():
            stats_output = gr.Textbox(label="Statistics", lines=8)
            summary_output = gr.Textbox(label="Summary", lines=8)
        
        with gr.Row():
            pos_output = gr.Textbox(label="Positive Reviews", lines=6)
            neg_output = gr.Textbox(label="Negative Reviews", lines=6)
        
        analyze_btn.click(
            fn=analyze_reviews,
            inputs=[file_input],
            outputs=[stats_output, summary_output, pos_output, neg_output]
        )
    
    with gr.Tab("💬 Chat with AI"):
        gr.Markdown("Ask questions about the analyzed reviews")
        chatbot = gr.ChatInterface(
            fn=chat_with_reviews,
            examples=[
                "What do customers like most?",
                "What are the main complaints?",
                "Should I buy this product?",
                "Summarize the reviews in one sentence",
                "What percentage of reviews are positive?"
            ],
            title=""
        )

print("App ready!")
demo.launch(server_name="0.0.0.0", server_port=7860)
