import re

def clean_text(text):
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()

def clean_reviews(texts):
    return [clean_text(text) for text in texts]
