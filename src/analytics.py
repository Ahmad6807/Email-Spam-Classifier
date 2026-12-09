import os
import pandas as pd
from collections import Counter
from functools import lru_cache

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'spam.csv')

STOP_WORDS = {
    'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'can', 'could',
    'shall', 'should', 'may', 'might', 'must', 'to', 'of', 'in', 'for', 'on',
    'with', 'at', 'by', 'from', 'as', 'into', 'through', 'during', 'before',
    'after', 'above', 'below', 'between', 'out', 'off', 'over', 'under',
    'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where',
    'why', 'how', 'all', 'each', 'every', 'both', 'few', 'more', 'most',
    'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same',
    'so', 'than', 'too', 'very', 'just', 'because', 'until', 'while',
    'it', 'its', 'this', 'that', 'these', 'those', 'i', 'me', 'my', 'myself',
    'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours', 'yourself',
    'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers',
    'herself', 'they', 'them', 'their', 'theirs', 'themselves', 'what',
    'which', 'who', 'whom', 'whose', 'about', 'if', 'but', 'and', 'or',
    'up', 'down', 'like', 'also', 'get', 'got', 'oh', 'ok', 'go', 'going',
    'come', 'let', 'know',
}


@lru_cache(maxsize=1)
def _read_data():
    df = pd.read_csv(DATA_PATH, sep='\t', header=None, names=['label', 'message'], encoding='latin-1')
    df = df[['label', 'message']].dropna().drop_duplicates()
    return df


def load_training_data():
    """Return a copy of the training corpus. Callers may add columns safely."""
    return _read_data().copy()


def _top_words(label, top_n):
    df = _read_data()
    texts = df[df['label'] == label]['message']
    words = (
        word
        for text in texts.astype(str)
        for word in text.lower().split()
        if word.isalpha() and len(word) > 2 and word not in STOP_WORDS
    )
    return Counter(words).most_common(top_n)


def get_spam_keywords(top_n=20):
    return _top_words('spam', top_n)


def get_ham_keywords(top_n=20):
    return _top_words('ham', top_n)


def get_spam_ham_distribution():
    df = _read_data()
    return df['label'].value_counts().to_dict()
