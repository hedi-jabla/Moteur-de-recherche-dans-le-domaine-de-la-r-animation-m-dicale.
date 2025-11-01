import pandas as pd 
import string 
from unidecode import unidecode
import re 
from chargement_corpus import read_file
def nettoyer_normaliser(corpus):
    df = pd.DataFrame(list(corpus.items()), columns=['doc_id', 'contenu_brut'])
    df['contenu_brut'] = df['contenu_brut'].str.lower()
    punctuation_chars = string.punctuation
    df['contenu_brut'] = df['contenu_brut'].str.replace(f"[{re.escape(punctuation_chars)}]", " ", regex=True)
    df['contenu_brut'] = df['contenu_brut'].apply(unidecode)
    df['contenu_brut'] = df['contenu_brut'].str.replace(r'\s+', ' ', regex=True)
    
    return df

