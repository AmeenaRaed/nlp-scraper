import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib #used to save and load ml objects


train_df = pd.read_csv("data/bbc_news_train.csv")
test_df = pd.read_csv("data/bbc_news_tests.csv")

# print(train_df.head())
# print(train_df.columns)

x_train = train_df["Text"]
y_train = train_df["Category"]

x_test = test_df["Text"]
y_test = test_df["Category"]

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            lowercase=True
        )
    ),
    (
        "classifier",
        LinearSVC()
    )
])

model.fit(x_train, y_train)

predictions = model.predict(x_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print(f"Test accuracy: {accuracy:.2%}")

joblib.dump(
    model,
    "results/topic_classifier.pkl"
)