import os
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score


# Load datasets
train = pd.read_csv("C:/Users/Perso/Desktop/lavanyapattabathuni32@gmail.com/lavanyapattabathuni32@gmail.com/data/sentiment/train.csv")
dev   = pd.read_csv("C:/Users/Perso/Desktop/lavanyapattabathuni32@gmail.com/lavanyapattabathuni32@gmail.com/data/sentiment/dev.csv")
test  = pd.read_csv("C:/Users/Perso/Desktop/lavanyapattabathuni32@gmail.com/lavanyapattabathuni32@gmail.com/data/sentiment/test.csv")


# Preprocessing function
def preprocess(text):
    text = str(text).lower().strip()                       # lowercase and strip
    text = re.sub(r'http\S+|www\S+', '', text)             # remove URLs
    text = re.sub(r'[^a-zA-Z\s]', '', text)                # remove punctuation and numbers
    return text

train['text'] = train['text'].apply(preprocess)
dev['text']   = dev['text'].apply(preprocess)
test['text']  = test['text'].apply(preprocess)


# Build pipeline: TF-IDF + Logistic Regression
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=20000,       # more features capture more information
        ngram_range=(1,3),        # unigrams, bigrams, trigrams
        min_df=3,                 # ignore very rare words
        max_df=0.9,               # ignore very common words
        sublinear_tf=True         # TF = 1 + log(TF), improves performance
    )),
    ('clf', LogisticRegression(
        max_iter=4000,
        class_weight='balanced',
        C=2.0,
        solver='liblinear'
    ))
])



# Train model
pipeline.fit(train['text'], train['label'])


# Evaluate on dev set
dev_pred = pipeline.predict(dev['text'])
print("Dev Accuracy:", accuracy_score(dev['label'], dev_pred))
print("Dev F1:", f1_score(dev['label'], dev_pred))


# Predict on test set
test_pred = pipeline.predict(test['text'])
submission = pd.DataFrame({
    "text": test['text'],
    "label": test_pred
})



# Save submission to your desired folder
submission.to_csv(
    "C:/Users/Perso/Desktop/lavanyapattabathuni32@gmail.com/lavanyapattabathuni32@gmail.com/submission/sentiment_submission.csv",
    index=False
)
print("Test predictions saved!")