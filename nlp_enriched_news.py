import pandas as pd 
import spacy
import joblib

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

def detect_entities(text):
    entities = []
    doc = nlp(text)
    
    for ent in doc.ents:
        if ent.label_ == "ORG":
            entities.append(ent.text)
    
    return entities

def detect_topic(text):
    topic = topic_model.predict([text])
    
    return topic