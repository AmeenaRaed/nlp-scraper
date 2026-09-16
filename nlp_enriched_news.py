import pandas as pd 
import spacy
import joblib
import string
import nltk
nltk.download('stopwords')

from nltk.corpus import stopwords
from sentiment_analysis import analyze_sentiment
from nltk.stem import PorterStemmer

#Preprocess here?*****************

# The script nlp_eneriched_news.py should:

# Save a DataFrame with the following struct and store the result in a csv file, enhancend_news.csv:
# Unique ID (`uuid` or `int`)
# URL (`str`)
# Date scraped (`date`)
# Headline (`str`)
# Body (`str`)
# Org (`list str`)
# Topics (`list str`)
# Sentiment (`list float` or `float`)
# Scandal_distance (`float`)
# Top_10 (`bool`)

nlp = spacy.load("en_core_web_sm")

topic_model = joblib.load(
    "results/topic_classifier.pkl"
)

df = pd.read_csv("data/news.csv")

print(df)

df.insert(0, "id", range(1, len(df) + 1))

df.to_csv(
    "results/enhanced_news.csv",
    index=False
)

text = pd.read_csv("results/enhanced_news.csv")

#lowercase✔, punctuation removal✔
#text tokenization at sentence and word levels
#Remove stop words✔ 
#stemming✔ 
def preprocess_text(text):
    text = text.lower()
    
    PUNCT_TO_REMOVE = string.punctuation
    text = ' '.join(text.translate(str.maketrans('', '', PUNCT_TO_REMOVE)).split())
    
    STOPWORDS = set(stopwords.words('english'))
    text = ' '.join([word for word in str(text).split() if word not in STOPWORDS])
    
    stemmer = PorterStemmer()
    text = ' '.join([stemmer.stem(word) for word in text.split()])
    
    return text

def detect_entities(text):
    entities = []
    doc = nlp(text)
    
    for ent in doc.ents:
        if ent.label_ == "ORG":
            entities.append(ent.text)
    
    return entities

def detect_topic(text):
    return topic_model.predict([text])[0]

def enrich_article(row):
    article_text = row.get("body", "")
    if pd.isna(article_text):
        article_text = ""
    else:
        article_text = str(article_text)
        
    article_text = preprocess_text(article_text)
    sentiment = analyze_sentiment(article_text)
    return pd.Series({
        "org": detect_entities(article_text),
        "topic": detect_topic(article_text),
        "sentiment": sentiment["sentiment"],
        "sentiment_score": sentiment["sentiment_score"],
    })


text[["org", "topic", "sentiment", "sentiment_score"]] = text.apply(
    enrich_article,
    axis=1,
)

print(text[["org", "topic", "sentiment", "sentiment_score"]].head())

text.to_csv("results/enhanced_news.csv", index=False)
    