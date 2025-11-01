import pandas as pd
import spacy

# Charger le modèle spaCy
nlp = spacy.load('fr_core_news_sm')

def tokenizer_segmenter(df):

    print("📝 Segmentation et tokenisation en cours...")
    
    # Segmentation en phrases
    df['phrases'] = df['contenu_brut'].apply(lambda x: [sent.text for sent in nlp(x).sents])
    
    # Tokenisation en mots
    df['tokens'] = df['contenu_brut'].apply(lambda x: [token.text for token in nlp(x)])
    
    return df
