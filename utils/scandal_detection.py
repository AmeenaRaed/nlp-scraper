from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import spacy

nlp = spacy.load("en_core_web_sm")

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
