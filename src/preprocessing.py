import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize


def download_nltk_resources():
    for res in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
        nltk.download(res, quiet=True)


def normalize(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   
    text = re.sub(r"<[^>]+>", " ", text)           
    text = re.sub(r"&\w+;", " ", text)              
    text = re.sub(r"[^a-z0-9\s]", " ", text)        
    text = re.sub(r"\s+", " ", text).strip()        
    return text


def tokenize_words(text: str):
    return word_tokenize(text)


def remove_stopwords(tokens):
    stop = set(stopwords.words("english"))
    return [t for t in tokens if t not in stop]


def stem(tokens):
    stemmer = PorterStemmer()
    return [stemmer.stem(t) for t in tokens]


def lemmatize(tokens):
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(t) for t in tokens]


def preprocess(text: str, use_stopwords=True, mode="lemma") -> str:
    tokens = tokenize_words(normalize(text))
    if use_stopwords:
        tokens = remove_stopwords(tokens)
    if mode == "lemma":
        tokens = lemmatize(tokens)
    elif mode == "stem":
        tokens = stem(tokens)
    return " ".join(tokens)
