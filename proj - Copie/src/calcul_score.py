import math
import pandas as pd
from chargement_corpus import read_file
from preprocessing import nettoyer_normaliser
from filtrage import filtrer_dataframe
from vocabulaire import construire_vocabulaire
from index_inverse import creer_index_inverse

class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1 = k1
        self.b = b
        self.index_inverse = None
        self.vocabulaire = None
        self.doc_metadata = None
        self.avgdl = 0  # Longueur moyenne des documents
    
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
        
        print(f" BM25 initialisé: {len(self.doc_metadata)} documents, avgdl={self.avgdl:.1f}")
    
    def calculer_idf(self, terme):
        if terme not in self.vocabulaire:
            return 0
        
        N = len(self.doc_metadata)
        df = self.vocabulaire[terme]['df']
        
        # Éviter la division par zéro
        if df == 0:
            return 0
        
        return math.log((N - df + 0.5) / (df + 0.5) + 1)
    
    def calculer_score_bm25(self, doc_id, termes_requete):
        if doc_id not in self.doc_metadata:
            return 0.0
        
        score_total = 0.0
        longueur_doc = self.doc_metadata[doc_id]['longueur']
        for terme in termes_requete:
            # Vérifier si le terme existe dans l'index
            if terme not in self.index_inverse or doc_id not in self.index_inverse[terme]:
                continue
            
            # TF dans le document (nombre d'occurrences)
            tf = len(self.index_inverse[terme][doc_id])
            
            # IDF du terme
            idf = self.calculer_idf(terme)
            
            # Calcul du score BM25 pour ce terme
            numerateur = tf * (self.k1 + 1)
            denominateur = tf + self.k1 * (1 - self.b + self.b * (longueur_doc / self.avgdl))
            
            if denominateur > 0:
                score_total += idf * (numerateur / denominateur)
        
        return score_total
    
    def rechercher(self, requete_terms, top_k=10):
        if not self.index_inverse or not self.doc_metadata:
            print(" Modèle BM25 non initialisé")
            return []
        
        print(f"🔍 Recherche BM25: '{' '.join(requete_terms)}'")
        documents_candidats = set()
        for terme in requete_terms:
            if terme in self.index_inverse:
                documents_candidats.update(self.index_inverse[terme].keys())
        
        # Calcul des scores pour chaque document candidat
        resultats = []
        for doc_id in documents_candidats:
            score = self.calculer_score_bm25(doc_id, requete_terms)
            if score > 0:
                resultats.append({
                    'doc_id': doc_id,
                    'score': score,
                    'longueur': self.doc_metadata[doc_id]['longueur']
                })
        
        # Tri par score décroissant
        resultats_tries = sorted(resultats, key=lambda x: x['score'], reverse=True)
        
        print(f"✅ {len(resultats_tries)} documents trouvés")
        return resultats_tries[:top_k]
    
    def afficher_resultats(self, resultats):
        """
        Affiche les résultats de recherche
        """
        if not resultats:
            print(" Aucun résultat trouvé")
            return
        
        print(f"\n TOP {len(resultats)} RÉSULTATS:")
        for i, res in enumerate(resultats, 1):
            print(f"{i:2d}. {res['doc_id']} (score: {res['score']:.4f}, tokens: {res['longueur']})")


    