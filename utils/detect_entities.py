import joblib
from .scandal_detection import nlp

def detect_entities(text):
    entities = []
    doc = nlp(text)
    
    for ent in doc.ents:
        if ent.label_ == "ORG":
            entities.append(ent.text)
    
    return entities

topic_model = joblib.load(
    "results/topic_classifier.pkl"
)

def detect_topic(text):
    
    return topic_model.predict([text])[0]