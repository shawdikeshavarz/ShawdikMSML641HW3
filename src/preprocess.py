import utils

# import statements
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')



df = pd.read_csv('data/IMDB Dataset.csv')
# lowercase, punctuation, tokenize
df['review'] = df['review'].map(utils.preprocess_text)

# get top 10,000 most commons words
exploded_words = df['review'].explode()
word_counts_series = exploded_words.value_counts()
word_counts_series = word_counts_series.head(10000)
vocab = word_counts_series.to_dict()
# Converts tokens to Id's and creates token list
word_to_id = {word: i + 2 for i, word in enumerate(vocab.keys())}
word_to_id['<PAD>'] = 0
word_to_id['<OOV>'] = 1 
df['token_ids'] = df['review'].apply(lambda x: utils.tokens_to_ids(word_to_id, x))

# Apply the padding and truncation
df['padded_sequence_25'] = df['token_ids'].apply(lambda x: utils.pad_truncate_sequence(x, word_to_id, max_length=25 ))
df['padded_sequence_50'] = df['token_ids'].apply(lambda x: utils.pad_truncate_sequence(x, word_to_id, max_length=50))
df['padded_sequence_100'] = df['token_ids'].apply(lambda x: utils.pad_truncate_sequence(x, word_to_id, max_length=100))

X_train, X_test, y_train, y_test = utils.split_data(df)

X_train.reset_index(inplace=True)
X_test.reset_index(inplace=True)
y_train.reset_index(inplace=True)
y_test.reset_index(inplace=True)