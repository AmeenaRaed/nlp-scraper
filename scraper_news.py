#Scraper
import requests
from bs4 import BeautifulSoup
import pandas as pd

# unique ID **
# URL ✔
# date ✔
# headline ✔
# body ✔

def scrape_article_body(article_url):
    response = requests.get(article_url)

    if response.status_code != 200:
        print("Failed to fetch:", article_url)
        return None

    soup = BeautifulSoup(response.text, "html.parser")

    body_container = soup.find(
        "div",
        class_="entry-content"
    )

    if body_container is None:
        print("Could not find article body:", article_url)
        return None

    paragraphs = body_container.find_all("p")

    body = " ".join(
        p.get_text(" ", strip=True)
        for p in paragraphs
        if p.get_text(strip=True)
    )

    return body

base_url = "https://www.propublica.org/archive/page/{}"

all_articles = []

try:
    for page_num in range(1, 3):

        if page_num == 1:
            page_url = "https://www.propublica.org/archive"
        else:
            page_url = base_url.format(page_num)

        print("Scraping page:", page_url)

        response = requests.get(page_url)

        if response.status_code != 200:
            print("Failed:", page_url)
            break

        soup = BeautifulSoup(response.text, "html.parser")

        articles = soup.find_all(
            "li",
            class_="wp-block-post"
        )

        print("Found:", len(articles))

        for article in articles:
            headline_tag = article.find("h2", class_="story-card__hed")
            date_tag = article.find("time")

            if headline_tag:
                link_tag = headline_tag.find("a")

                headline = headline_tag.get_text(strip=True)
                article_url = link_tag.get("href") if link_tag else None
                if "/article/" not in article_url:
                    continue
                date = date_tag.get("datetime") if date_tag else None
                body = scrape_article_body(article_url)
                
                all_articles.append({
                "url": article_url,
                "date": date,
                "headline": headline,
                "body": body
                })
                
                print("Headline:", headline)
                print("URL:", article_url)
                print("Date:", date)
                # print("Body:", body)
                print()
                
                if len(all_articles) >= 300:
                    break                         
        # first_url = all_articles[0]["url"]

        # article_soup = scrape_article_body(first_url)

        
except KeyboardInterrupt:
    print("\nScraping interrupted. Saving collected articles...")
    
finally:
    if all_articles:
        df = pd.DataFrame(all_articles[:300])

        df.to_csv(
            "data/news.csv",
            index=False
        )

        print(f"\nSaved {len(df)} articles to data/news.csv")
    else:
        print("\nNo articles collected. Nothing to save.")