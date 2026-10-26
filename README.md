NLP Scraper
===========

This project scrapes news articles and enriches each article with:

- organizations detected by spaCy;
- a topic predicted by the trained BBC news classifier;
- VADER sentiment and its compound score;
- an environmental scandal distance;
- a flag for the ten articles with the strongest environmental signal.

Run the project
---------------

Install the packages listed in `requirments.txt`, then run the scripts from the
project directory:

```bash
python3 scraper_news.py
python3 results/training_model.py
python3 nlp_enriched_news.py
```

The final output is written to `results/enhancend_news.csv` with these columns:
`id`, `url`, `date`, `headline`, `body`, `org`, `topics`, `sentiment`,
`scandal_distance`, and `top_10`. The `org` and `topics` CSV cells contain JSON
arrays; dates are written in ISO format, sentiment and scandal distance are
numeric, and `top_10` is a boolean.

Scandal detection
-----------------

The scandal detector is deliberately simple and explainable. It uses a small
list of specific environmental phrases such as `air pollution`, `toxic waste`,
`oil spill`, `deforestation`, and `methane leak`. Ambiguous words such as
`disaster` are not used by themselves because they can describe non-environmental
events.

For each article, spaCy splits the text into sentences and keeps only sentences
that contain a detected organization. The environmental phrases and those
sentences are converted into TF-IDF vectors. TF-IDF is used as the embedding
because it is lightweight, available through scikit-learn already used by the
topic model, and easy to inspect: words that are important in a sentence get
higher weights.

Cosine similarity compares each environmental phrase with each organization
sentence. The stored `scandal_distance` is the highest cosine similarity

Therefore, a smaller distance means that an organization sentence is more
similar to an environmental phrase. Articles with no organization sentence get
the neutral distance `1.0`. The ten articles with the smallest distances are
marked `top_10 = True`.

This is a ranking signal, not proof that a company caused an environmental
scandal. A production system would add labelled examples and a stronger
sentence-embedding model for better semantic understanding.
