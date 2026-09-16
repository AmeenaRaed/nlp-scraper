import pandas as pd
import joblib #used to save and load ml objects
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.model_selection import learning_curve, StratifiedKFold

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

# Cross-validation strategy
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Calculate learning-curve scores
train_sizes, train_scores, validation_scores = learning_curve(
    estimator=model,
    X=x_train,
    y=y_train,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

# Calculate mean and standard deviation
train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)

validation_mean = validation_scores.mean(axis=1)
validation_std = validation_scores.std(axis=1)

# Create graph
plt.figure(figsize=(9, 6))

plt.plot(
    train_sizes,
    train_mean,
    marker="o",
    label="Training accuracy"
)

plt.plot(
    train_sizes,
    validation_mean,
    marker="o",
    label="Validation accuracy"
)

# Show variation between cross-validation folds
plt.fill_between(
    train_sizes,
    train_mean - train_std,
    train_mean + train_std,
    alpha=0.15
)

plt.fill_between(
    train_sizes,
    validation_mean - validation_std,
    validation_mean + validation_std,
    alpha=0.15
)

plt.title("Topic Classifier Learning Curve")
plt.xlabel("Number of training examples")
plt.ylabel("Accuracy")
plt.ylim(0.5, 1.02)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

# Save the image
plt.savefig(
    "results/learning_curves.png",
    dpi=300,
    bbox_inches="tight"
)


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