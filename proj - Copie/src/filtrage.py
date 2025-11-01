import pandas as pd 
import string
import spacy
from nltk.corpus import stopwords
nlp = spacy.load('fr_core_news_sm')

stop_words = set(stopwords.words('french'))
whitelist = ['o2', 'fio2', 'ph', 'peep', 'spo2', 'pao2', 'paco2', 'sao2', 
    'bic', 'na', 'k', 'cr', 'fr', 'fc', 'ta', 'pam', 'pvc', 'svc',
    'ecg', 'eeg', 'irm', 'scanner', 'cpap', 'bipap', 'vo2', 'vco2',
    'mg', 'ml', 'l', 'kg', 'g', 'cm', 'mm', 'h', 'min', 'sec', 'j',
    'mmol', 'meq', 'iu', 'ui', 'dl', 'l/min', 'cmh2o', 'mmhg', 'kpa',
    'os', 'oeil', 'nez', 'bras', 'main', 'pied', 'dos', 'cou', 'sein',
    'sang', 'pus', 'urine', 'lcr', 'as', 'ai', 'ec', 'vo', 'vs', 'ps']

def appliquer_filtrage(text):
    doc = nlp(text)
    result = []
    
    for token in doc:
        if token.text.lower() in whitelist:
            result.append(token.text.lower())  
        
        # STOPWORDS → SUPPRIMER
        elif token.text.lower() in stop_words:
            continue
        
        # NOMS, ADJECTIFS, VERBES → LEMMATISER
        elif token.pos_ in ['ADJ', 'VERB', 'NOUN']:
            result.append(token.lemma_.lower())

    return result

def filtrer_dataframe(df):
    df['tokens_filtrés'] = df['contenu_brut'].apply(appliquer_filtrage)
    return df