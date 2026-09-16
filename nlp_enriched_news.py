import pandas as pd 
import spacy
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentiment_analysis import analyze_sentiment

nlp = spacy.load("en_core_web_sm")

topic_model = joblib.load(
    "results/topic_classifier.pkl"
)

df = pd.read_csv("data/news.csv")

print(df)

df.insert(0, "id", range(1, len(df) + 1))

text = df.copy()

SCANDAL_KEYWORDS = [
    "air pollution",
    "water pollution",
    "toxic waste",
    "hazardous waste",
    "oil spill",
    "chemical spill",
    "contaminated water",
    "environmental contamination",
    "greenhouse gas emissions",
    "methane leak",
    "deforestation",
    "illegal logging",
]

def detect_entities(text):
    entities = []
    doc = nlp(text)
    
    for ent in doc.ents:
        if ent.label_ == "ORG":
            entities.append(ent.text)
    
    return entities

def detect_topic(text):
    return topic_model.predict([text])[0]

def detect_scandal(text, entities):
    if not entities:
        return 1.0

    document = nlp(text)
    entity_sentences = []

    for sentence in document.sents:
        sentence_text = sentence.text.lower()
        if any(entity.lower() in sentence_text for entity in entities):
            entity_sentences.append(sentence.text)

    if not entity_sentences:
        return 1.0

    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(SCANDAL_KEYWORDS + entity_sentences)
    keyword_vectors = vectors[:len(SCANDAL_KEYWORDS)]
    sentence_vectors = vectors[len(SCANDAL_KEYWORDS):]
    similarities = cosine_similarity(keyword_vectors, sentence_vectors)

    return float(1 - similarities.max())

def enrich_article(row):
    headline = row.get("headline", "")
    body = row.get("body", "")
    headline = "" if pd.isna(headline) else str(headline)
    body = "" if pd.isna(body) else str(body)
    article_text = f"{headline}. {body}"
        
    entities = detect_entities(article_text)
    sentiment = analyze_sentiment(article_text)
    return pd.Series({
        "org": entities,
        "topic": detect_topic(article_text),
        "sentiment": sentiment["sentiment"],
        "sentiment_score": sentiment["sentiment_score"],
        "scandal_distance": detect_scandal(article_text, entities),
    })


text[[
    "org",
    "topic",
    "sentiment",
    "sentiment_score",
    "scandal_distance",
]] = text.apply(
    enrich_article,
    axis=1,
)

print(text[["scandal_distance"]])

text["top_10"] = False
top_articles = text["scandal_distance"].nsmallest(10).index
text.loc[top_articles, "top_10"] = True

text.to_csv("results/enhanced_news.csv", index=False)
    