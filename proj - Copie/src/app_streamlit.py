import streamlit as st
import pickle
import os
import math
import pandas as pd

# Classe BM25 
class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1 = k1
        self.b = b
        self.index_inverse = None
        self.vocabulaire = None
        self.doc_metadata = None
        self.avgdl = 0
    
    def initialiser(self, df, index_inverse, vocabulaire):
        self.index_inverse = index_inverse
        self.vocabulaire = vocabulaire
        self.doc_metadata = {}
        longueurs = []
        
        for idx, row in df.iterrows():
            doc_id = row['doc_id']
            longueur = len(row['tokens_filtrés'])
            self.doc_metadata[doc_id] = {'longueur': longueur}
            longueurs.append(longueur)
        
        self.avgdl = sum(longueurs) / len(longueurs) if longueurs else 0
    
    def calculer_idf(self, terme):
        if terme not in self.vocabulaire: return 0
        N = len(self.doc_metadata)
        df = self.vocabulaire[terme]['df']
        if df == 0: return 0
        return math.log((N - df + 0.5) / (df + 0.5) + 1)
    
    def calculer_score_bm25(self, doc_id, termes_requete):
        if doc_id not in self.doc_metadata: return 0.0
        score_total = 0.0
        longueur_doc = self.doc_metadata[doc_id]['longueur']
        
        for terme in termes_requete:
            if terme not in self.index_inverse or doc_id not in self.index_inverse[terme]:
                continue
            tf = len(self.index_inverse[terme][doc_id])
            idf = self.calculer_idf(terme)
            numerateur = tf * (self.k1 + 1)
            denominateur = tf + self.k1 * (1 - self.b + self.b * (longueur_doc / self.avgdl))
            if denominateur > 0:
                score_total += idf * (numerateur / denominateur)
        return score_total
    
    def rechercher(self, requete_terms, top_k=10):
        if not self.index_inverse or not self.doc_metadata: return []
        documents_candidats = set()
        for terme in requete_terms:
            if terme in self.index_inverse:
                documents_candidats.update(self.index_inverse[terme].keys())
        
        resultats = []
        for doc_id in documents_candidats:
            score = self.calculer_score_bm25(doc_id, requete_terms)
            if score > 0:
                resultats.append({'doc_id': doc_id, 'score': score})
        
        return sorted(resultats, key=lambda x: x['score'], reverse=True)[:top_k]

# Chargement des données
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

try:
    with st.spinner("Chargement..."):
        index_path = os.path.join(parent_dir, "index", "index.pkl")
        with open(index_path, "rb") as f:
            index_inverse = pickle.load(f)
        
        doc_ids = list(set(doc_id for term_data in index_inverse.values() for doc_id in term_data.keys()))
        df = pd.DataFrame({'doc_id': doc_ids, 'tokens_filtrés': [['token'] for _ in doc_ids]})
        
        vocabulaire = {}
        for terme, docs in index_inverse.items():
            vocabulaire[terme] = {'df': len(docs)}

except Exception as e:
    st.error(f"Erreur: {e}")
    st.stop()

# initialisation
bm25_model = BM25()
bm25_model.initialiser(df, index_inverse, vocabulaire)

# Interface 
st.title("🔍 Recherche Médicale")

query = st.text_input("Rechercher:", placeholder="saisissez des mots-clés...")

if st.button("Rechercher") and query.strip():
    terms = query.lower().split()
    results = bm25_model.rechercher(terms, top_k=10)
    
    if results:
        st.write(f"**{len(results)} résultats pour '{query}':**")
        for i, result in enumerate(results, 1):
            st.write(f"{i}. Doc {result['doc_id']} - Score: {result['score']:.4f}")
    else:
        st.write("Aucun résultat trouvé.")