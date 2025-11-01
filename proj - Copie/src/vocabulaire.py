import math
from collections import Counter
import pandas as pd
from chargement_corpus import read_file
from preprocessing import nettoyer_normaliser
from filtrage import filtrer_dataframe
def construire_vocabulaire(df):
    vocab = sorted(set(word for tokens in df['tokens_filtrés'] for word in tokens))
    
    # 2. Nombre de documents
    N = len(df)
    
    # 3. Initialisation
    tf_list = []
    df_count = {word: 0 for word in vocab}
    
    # 4. Calcul TF et DF
    for tokens in df['tokens_filtrés']:
        counter_tokens = Counter(tokens)        # Compte occurrences dans le document
        total_words = len(tokens)               # Nombre total de mots dans le document
        tf = {word: counter_tokens[word] / total_words for word in vocab}  # Fréquence relative
        tf_list.append(tf)
        
        for word in set(tokens):                # Set pour compter DF une seule fois par doc
            df_count[word] += 1
    
    # 5. Calcul IDF : IDF = log(N / DF)
    idf = {word: math.log(N / df_count[word]) for word in vocab}
    
    # 6. Ajouter TF au DataFrame
    df['tf'] = tf_list
    
    # 7. Créer le dictionnaire complet du vocabulaire
    vocabulaire_complet = {}
    for word in vocab:
        vocabulaire_complet[word] = {
            'tf_global': sum(tf_dict[word] for tf_dict in tf_list),  # TF global
            'df': df_count[word],                                    # Document Frequency
            'idf': idf[word]                                         # Inverse Document Frequency
        }
    
    print(f"✅ Vocabulaire construit: {len(vocab)} termes uniques")
    
    return df, vocabulaire_complet

def afficher_vocabulaire(vocabulaire, top_n=10):
    """Affiche les statistiques du vocabulaire"""
    print(f"\n📊 VOCABULAIRE - {len(vocabulaire)} termes uniques")
    print(f"\n🔝 Top {top_n} termes par fréquence (TF):")
    
    termes_tries = sorted(vocabulaire.items(), key=lambda x: x[1]['tf_global'], reverse=True)[:top_n]
    
    for terme, stats in termes_tries:
        print(f"  {terme}: TF={stats['tf_global']:.4f}, DF={stats['df']}, IDF={stats['idf']:.4f}")

def sauvegarder_vocabulaire(vocabulaire, filename="index/vocab.csv"):
    """Sauvegarde le vocabulaire en CSV"""
    import os
    os.makedirs("index", exist_ok=True)
    
    data = []
    for terme, stats in vocabulaire.items():
        data.append({
            'terme': terme,
            'tf_global': stats['tf_global'],
            'df': stats['df'],
            'idf': stats['idf']
        })
    
    df_vocab = pd.DataFrame(data)
    df_vocab.to_csv(filename, index=False, encoding='utf-8')
    print(f" Vocabulaire sauvegardé: {filename}")
    
    return df_vocab