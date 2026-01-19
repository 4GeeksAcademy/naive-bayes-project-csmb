# Import libraries

import pandas as pd
import numpy as np
import random as rnd
import sklearn as skl
import seaborn as sn
import matplotlib.pyplot as plt
import sympy as sp
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from scipy.stats import chi2_contingency
from wordcloud import WordCloud
import warnings
from IPython.display import display, Math
from pickle import dump

warnings.filterwarnings('ignore')

pd.options.display.float_format = '{:,.3f}'.format
#pd.set_option('display.max_columns', None)
#pd.set_option('display.max_rows', None)

# Import data
dfSentiment = pd.read_csv("https://raw.githubusercontent.com/4GeeksAcademy/naive-bayes-project-tutorial/main/playstore_reviews.csv")

# Data inspection

print(dfSentiment.shape)
print(dfSentiment.info())

# Verify duplicates and NANs

if dfSentiment.duplicated().any().any():
    dfSentiment = dfSentiment.drop_duplicates()

if dfSentiment.isna().any().any():
    dfSentiment = dfSentiment.dropna()

# Removing package_name column as it is not relevant for the analysis
dfSentiment = dfSentiment.drop(columns=['package_name'])

# Visualizing target variable distribution in a pie chart
polarity_counts = dfSentiment['polarity'].value_counts()
plt.figure(figsize=(6, 6))
plt.pie(polarity_counts, labels=['Negative sentiment', 'Positive sentiment'], autopct='%1.1f%%', startangle=140, colors=sn.color_palette("colorblind"))
plt.title('Distribution of Sentiment Classes')
plt.axis('equal')
plt.show()

# Loop through the reviews and generate a word cloud
all_reviews = ' '.join(str(comments).lower() for comments in dfSentiment['review'])
wordcloud = WordCloud(colormap='tab20c').generate(all_reviews)
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud of App Reviews')
plt.show()

# Removing spaces and converting the text to lowercase:
dfSentiment["review"] = dfSentiment["review"].str.strip().str.lower()

# Divide the dataset into train and test
X = dfSentiment['review']
y = dfSentiment['polarity']
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state = 42, train_size = 0.8)

# Continue with text preprocessing, model training, and evaluation...
vec_model = CountVectorizer(stop_words = "english")
X_train   = vec_model.fit_transform(X_train).toarray()
X_test    = vec_model.transform(X_test).toarray()

## Naive Bayes model

# Gaussian

sentiment_model = GaussianNB()
sentiment_model.fit(X_train, y_train)

# Perform prediction
y_pred = sentiment_model.predict(X_test)

# Compute accuracy, precision, recall, and f1 score
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f'The accuracy score of the Gaussian model is: {accuracy}\n')
print(f'The precision score of the Gaussian model is: {precision}\n')
print(f'The recall score of the Gaussian model is: {recall}\n')
print(f'The F1 score of the Gaussian model is: {f1}')

# Multinomial

sentiment_model = MultinomialNB()
sentiment_model.fit(X_train, y_train)

# Perform prediction
y_pred = sentiment_model.predict(X_test)

# Compute accuracy, precision, recall, and f1 score
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f'The accuracy score of the Multinomial model is: {accuracy}\n')
print(f'The precision score of the Multinomial model is: {precision}\n')
print(f'The recall score of the Multinomial model is: {recall}\n')
print(f'The F1 score of the Multinomial model is: {f1}')

# Bernoulli

sentiment_model = BernoulliNB()
sentiment_model.fit(X_train, y_train)

# Perform prediction
y_pred = sentiment_model.predict(X_test)

# Compute accuracy, precision, recall, and f1 score
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f'The accuracy score of the Bernoulli model is: {accuracy}\n')
print(f'The precision score of the Bernoulli model is: {precision}\n')
print(f'The recall score of the Bernoulli model is: {recall}\n')
print(f'The F1 score of the Bernoulli model is: {f1}')

"""
Summary of results

| Metric | Gaussian | Multinomial | Bernoulli |
|:---:|:---:|:---:|:---:|
| Accuracy | 0.8044 | 0.8156 | 0.7709 |
| Precision | 0.6875 | 0.7272 | 0.7000 |
| Recall | 0.6226 | 0.6038 | 0.3962 |
| F1 score | 0.6535 | 0.6598 | 0.5060 |

The Bernoulli model is the worst model accross the board.

The best models in terms of accuracy are Gaussian and Multinomial based on the accuracy score, with both sitting at around 80 %,
with the Multinomial model being slight better than the Gaussian. In terms of precision, the Multinomial is also better than the Gaussian,
with a 72.7 % compared to 68.5 % in the case of the Gaussian. Conversely, the Gaussian model is better at recall than the Multinomial with 
62.3 % compared to a 60.4 %. This balances both models F1 score with extremely similar values at ~65-66 %.

Based on the previous analysis, the Gaussian model will be used for further training using a random forest approach to improve its performance
since it is slightly better at predicting false negatives than the Multinomial model
"""

# Stacked models

sentiment_model_gnb = GaussianNB()
sentiment_model_rfc = RandomForestClassifier(n_estimators=200,random_state=42)


# Stacking
sentiment_model_stack = StackingClassifier(
    estimators=[('sentiment_model_rfc', sentiment_model_rfc)],
    final_estimator=sentiment_model_gnb
)

sentiment_model_stack.fit(X_train, y_train)
y_pred = sentiment_model_stack.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f'The accuracy score of the stacked model is: {accuracy}\n')
print(f'The precision score of the stacked model is: {precision}\n')
print(f'The recall score of the stacked model is: {recall}\n')
print(f'The F1 score of the stacked model is: {f1}\n')

print(classification_report(y_test,y_pred))

"""
The use of a random forest allows to further increase all classification scores, 
thereby, providing a better clasification model than the Gaussian model alone.
"""

## Save the model
dump(sentiment_model_stack, open("sentiment_model_stack.sav", "wb"))