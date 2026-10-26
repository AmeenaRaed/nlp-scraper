# NLP Scraper

An NLP-enriched news intelligence project. It collects articles from a news
source, then independently processes the saved articles to identify
organizations, classify article topics, estimate sentiment, and rank possible
environmental scandal signals.

The project also applies text preprocessing, tokenization, stop-word removal, stemming, and bag-of-words features. 

## Project goals

- Collect up to 300 news articles and store their URL, date, headline, and body.
- Detect organization entities (`ORG`) in article text.
- Classify each article as a topic learned from the supplied BBC news data.
- Estimate positive, negative, or neutral sentiment with NLTK VADER.
- Rank articles for possible environmental-scandal signals.
- Save an enriched CSV and a topic-classifier learning-curve plot.

The scraper and NLP engine run separately: scrape articles first, train the
topic model, then enrich the saved articles.

## Repository layout

```text
.
├── data/
│   ├── bbc_news_tests.csv
│   ├── bbc_news_train.csv
│   └── news.csv                 # Created by the scraper
├── nlp_enriched_news.py
├── requirements.txt
├── results/
│   ├── enhanced_news.csv        # Created by the NLP engine
│   ├── learning_curves.png      # Created by model training
│   ├── topic_classifier.pkl     # Created by model training
│   └── training_model.py
├── scraper_news.py
└── utils/
    ├── detect_entities.py
    ├── scandal_detection.py
    └── sentiment_analysis.py
```

## Environment setup

Use Python 3 with a virtual environment. The dependencies and spaCy model
version are pinned in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.
The requirements file pins the Python packages and installs the
`en_core_web_sm` spaCy model. Internet access is needed to scrape articles;
NLTK downloads VADER's lexicon when the sentiment module is imported.

## Run the project

Run commands from the repository root.

### 1. Scrape news articles

```bash
python3 scraper_news.py
```

The scraper reads ProPublica's archive pages, requests article pages, and
writes the collected records to `data/news.csv`. It stops after collecting
300 records or exhausting the pages it visits. Press `Ctrl+C` to stop early;
the records collected so far are saved. The scraper may collect fewer than
300 if the source changes, requests fail, or the visited pages do not contain
enough matching articles.

### 2. Train and evaluate the topic classifier

```bash
python3 results/training_model.py
```

The script trains a scikit-learn pipeline consisting of an English-stop-word
TF-IDF vectorizer and a `LinearSVC` classifier, using `Text` and `Category`
from `data/bbc_news_train.csv`. It evaluates the fitted model on
`data/bbc_news_tests.csv`, prints the test accuracy, and saves:

- `results/topic_classifier.pkl`
- `results/learning_curves.png`

The topic classifier achieves a test accuracy of approximately **98.37%**.  

The learning curve plots training accuracy against stratified five-fold cross-validation accuracy at increasing training-set sizes. A large, persistent gap between the curves can indicate overfitting, where the model fits the training examples substantially better than unseen data. In this project, the high cross-validation accuracy and relatively small, decreasing gap suggest that the model generalizes well and does not exhibit severe overfitting. However, the learning curve alone cannot guarantee generalization; the held-out test accuracy provides additional evidence of the model's performance on unseen data.

Run model training before the NLP engine. The entity/topic utility loads
`results/topic_classifier.pkl` when imported, so the file must exist.

### 3. Enrich the scraped articles

```bash
python3 nlp_enriched_news.py
```

For each saved article, the engine prints progress for entity detection,
topic detection, sentiment analysis, and scandal detection. It writes the
results to `results/enhanced_news.csv`. If interrupted, it saves the articles
processed before the interruption.

The current output columns are:

| Column | Description |
| --- | --- |
| `id` | Sequential integer assigned during enrichment |
| `url` | Article URL |
| `date` | Parsed article date |
| `headline` | Article headline |
| `body` | Article body |
| `org` | JSON-encoded list of detected organizations |
| `topics` | JSON-encoded list containing the predicted topic |
| `sentiment` | VADER compound score, from -1 (most negative) to +1 (most positive) |
| `scandal_distance` | Distance from the environmental keyword phrases; lower means more similar |
| `top_10` | Boolean marking the ten rows with the smallest scandal distances |

## Scandal detection: embeddings and distance

The detector compares a small set of environmental phrases—such as `oil
spill`, `toxic waste`, `air pollution`, `deforestation`, and `methane leak`—
with sentences containing a detected organization. It avoids relying on
ambiguous single words such as `disaster`.

The selected representation is **TF-IDF**, built from the environmental
phrases and the organization-containing article sentences. TF-IDF is
lightweight, interpretable, and uses scikit-learn. It represents lexical overlap; it is not a
pre-trained, context-aware word embedding and may miss semantically related
sentences that use different wording.

The detector computes **cosine similarity** between the TF-IDF vectors, then
stores `1 - maximum_similarity` as `scandal_distance`. Thus, smaller values
mean a closer match to one of the environmental phrases. If no organization
is detected, or no sentence contains one, the distance is `1.0`. The engine
sets `top_10` on the ten rows with the smallest distances. This is a ranking
signal, not proof that an organization caused an environmental incident;
articles without a usable organization sentence can also have the fallback
distance of `1.0`, particularly when there are not ten lower-distance rows.
