# NLP Assignment No. 1
# Text Preprocessing Using NLTK

import nltk
import re

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


# Download required resources
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)


# Initialize tools
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))


# Text preprocessing function
def preprocess_text(text):

    if not text.strip():
        return []

    # 1. Tokenization
    tokens = word_tokenize(text)

    # 2. Filtration and script validation
    filtered_tokens = []

    for word in tokens:
        if re.fullmatch(r'[A-Za-z]+', word):
            filtered_tokens.append(word.lower())

    # 3. Stop word removal
    filtered_tokens = [
        word for word in filtered_tokens
        if word not in stop_words
    ]

    # 4. Stemming
    stemmed_words = [
        stemmer.stem(word)
        for word in filtered_tokens
    ]

    return stemmed_words


# Main program
if __name__ == "__main__":

    print("=" * 45)
    print(" NLP TEXT PREPROCESSING APPLICATION")
    print("=" * 45)

    text = """
    Natural Language Processing is an exciting field
    of Artificial Intelligence. It helps computers
    understand human languages. Students are learning
    different techniques for processing texts.
    """

    print("\nOriginal Text:")
    print(text)

    # Sentence tokenization
    sentences = sent_tokenize(text)

    print("\nSentence Tokenization:")
    print(sentences)

    # Word tokenization
    print("\nWord Tokenization:")
    print(word_tokenize(text))

    # Preprocessing
    result = preprocess_text(text)

    print("\nFinal Preprocessed Text:")
    print(result)

    print("\nPreprocessing Completed Successfully!")
