import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# load the dataset
df = pd.read_csv('train.txt', sep=';', header=None, names=['text','emotion'])

# lowercase
df['text'] = df['text'].str.lower()

# label encoding
emotion_map = {
    'sadness': 0,
    'anger': 1,
    'love': 2,
    'surprise': 3,
    'fear': 4,
    'joy': 5
}

df['emotion_encoded'] = df['emotion'].map(emotion_map)

# remove special characters

df['text'] = df['text'].apply(
    lambda x: re.sub(r'[^a-zA-Z\s]', '', x)
)

# remove extra spaces

df['text'] = df['text'].apply(
    lambda x: " ".join(x.split())
)

print(df.shape)
print(df['emotion'].value_counts())
print(df.isnull().sum())

# split the dataset into training and testing sets

X = df['text']
y = df['emotion_encoded']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# TF-IDF

tfidf = TfidfVectorizer()

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("Train Shape:", X_train_tfidf.shape)
print("Test Shape:", X_test_tfidf.shape)

# training a logistic regression model
from sklearn.linear_model import LogisticRegression

from sklearn.svm import LinearSVC

model = LinearSVC(
    class_weight='balanced'
)

model.fit(X_train_tfidf, y_train)

# evaluate the model

from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# classification report

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

# matrix
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print(cm)

