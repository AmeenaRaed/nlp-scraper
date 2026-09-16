import nltk
nltk.download('vader_lexicon')
from nltk.sentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

def analyze_sentiment(text):
    
    if not isinstance(text, str) or not text.strip():
        return {
            "sentiment": "neutral",
            "sentiment_score": 0.0
        }

    scores = analyzer.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"
        
    print("result: ",label, compound)
    return {
        "sentiment": label,
        "sentiment_score": compound
    }