import json
import pandas as pd 
from utils.scandal_detection import detect_scandal
from utils.sentiment_analysis import analyze_sentiment
from utils.detect_entities import detect_entities, detect_topic

df = pd.read_csv("data/news.csv")

df.insert(0, "id", range(1, len(df) + 1))

text = df.copy()

def enrich_article(row):
    headline = row.get("headline", "")
    body = row.get("body", "")
    headline = "" if pd.isna(headline) else str(headline)
    body = "" if pd.isna(body) else str(body)
    article_text = f"{headline}. {body}"

    print(f"\nEnriching {row.get('url', '')}:\n")

    print("---------- Detect entities ----------\n")
    entities = detect_entities(article_text)
    entity_count = len(entities)
    noun = "company" if entity_count == 1 else "companies"
    if entity_count == 0:
        print("Detected 0 companies")
    else:
        entity_text = (
            f"{', '.join(entities[:-1])} and {entities[-1]}"
            if entity_count > 1
            else entities[0]
        )
        verb = "is" if entity_count == 1 else "are"
        print(f"Detected {entity_count} {noun} which {verb} {entity_text}")

    print("\n---------- Topic detection ----------\n")
    print("Text preprocessing ...")
    topic = detect_topic(article_text)
    print(f"The topic of the article is: {topic}")

    print("\n---------- Sentiment analysis ----------\n")
    sentiment = analyze_sentiment(article_text)
    print(f"The article {headline} has a {sentiment['sentiment']} sentiment")

    print("\n---------- Scandal detection ----------\n")
    print("Computing embeddings and distance ...")
    scandal_distance = detect_scandal(article_text, entities)
    if scandal_distance < 1.0 and entities:
        print(f"Environmental scandal detected for {', '.join(entities)}")

    return pd.Series({
        "org": entities,
        "topic": topic,
        "sentiment": sentiment["sentiment"],
        "sentiment_score": sentiment["sentiment_score"],
        "scandal_distance": scandal_distance,
    })


results = {}

try:
    for index, row in text.iterrows():
        results[index] = enrich_article(row)

except KeyboardInterrupt:
    print("\nEnrichment interrupted. Saving completed articles...")

finally:
    if results:
        processed = pd.DataFrame.from_dict(results, orient="index")
        text = text.loc[processed.index].copy()

        for column in processed.columns:
            text[column] = processed[column]

        print(f"Processed {len(text)} articles.")
    else:
        print("No articles were processed.")
        raise SystemExit(130)

text["top_10"] = False
top_articles = text["scandal_distance"].nsmallest(10).index
text.loc[top_articles, "top_10"] = True

output = text.rename(
    columns={
        "topic": "topics",
        "sentiment_score": "sentiment",
    }
)

output["topics"] = output["topics"].map(lambda topic: [topic])
output["date"] = pd.to_datetime(output["date"], errors="coerce").dt.date
output = output[
    [
        "id",
        "url",
        "date",
        "headline",
        "body",
        "org",
        "topics",
        "sentiment",
        "scandal_distance",
        "top_10",
    ]
]

for column in ("org", "topics"):
    output[column] = output[column].map(
        lambda values: json.dumps(values, ensure_ascii=False)
    )

output.to_csv("results/enhanced_news.csv", index=False)
print("\nSaved enriched articles to results/enhancend_news.csv")
    