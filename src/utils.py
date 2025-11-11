import numpy as np
import pandas as pd
def format_name(first:str, last:str):
    return f"{last.upper()}, {first.capitalize()}"
data_files = "hello hows it going"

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


import torch, random
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)



def preprocess_text(text:str):
    # lowercase all text
    text = text.lower()
    
    # remove punctuation and special characters
    text = re.sub(r'<br />', ' ', text) 
    text = re.sub(r'[^\w\s.]', '', text)
    text = ' '.join(text.split())
    # tokenize the sentences
    stop_words = set(stopwords.words('english'))
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    
    return tokens



def tokens_to_ids(word_to_id:dict, tokens: list):
    token_ids = []
    for token in tokens:
        # Get the ID for the token, using '<OOV>' ID if the word is not in the vocabulary
        token_id = word_to_id.get(token, word_to_id['<OOV>'])
        token_ids.append(token_id)
    return token_ids



# Pads or truncates a sequence of token IDs to a fixed maximum length.
def pad_truncate_sequence(token_ids:list,  word_to_id:dict, max_length:int):
    if len(token_ids) >= max_length:
        # Truncate: Keep only the first max_length elements
        return token_ids[:max_length]
    else:
        # Pad: Append the padding ID (0) until the sequence reaches max_length
        padding_needed = max_length - len(token_ids)
        padding_ids = [word_to_id['<PAD>']] * padding_needed
        return token_ids + padding_ids








def split_data(df:pd.DataFrame):
    X = df['review']
    y = df['sentiment']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = .5, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test
