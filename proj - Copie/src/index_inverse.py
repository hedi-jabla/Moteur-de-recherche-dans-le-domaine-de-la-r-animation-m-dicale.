import json
import pickle
import os

def creer_index_inverse(df):
    index_inverse = {}
    
    for idx, row in df.iterrows():
        doc_id = row['doc_id']
        tokens = row['tokens_filtrés']
        
        # Ajouter les positions de chaque token
        for position, terme in enumerate(tokens):
            if terme not in index_inverse:
                index_inverse[terme] = {}
            
            if doc_id not in index_inverse[terme]:
                index_inverse[terme][doc_id] = []
            
            index_inverse[terme][doc_id].append(position)
    
    print(f" Index inversé créé: {len(index_inverse)} termes uniques")
    return index_inverse

def afficher_index_inverse(index_inverse, top_terms=5):
    """Affiche un aperçu de l'index inversé"""
    print(f"\n📊 APERÇU INDEX INVERSÉ - {len(index_inverse)} termes")
    
    terms_list = list(index_inverse.items())[:top_terms]
    
    for terme, docs in terms_list:
        print(f"\n '{terme}': apparaît dans {len(docs)} documents")
        for doc_id, positions in list(docs.items())[:3]:  # Affiche max 3 documents par terme
            print(f"   📄 {doc_id}: positions {positions[:5]}{'...' if len(positions) > 5 else ''}")

def sauvegarder_index_json(index_inverse, filename="index/index.json"):
    """Sauvegarde l'index inversé en JSON"""
    import os
    os.makedirs("index", exist_ok=True)
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(index_inverse, f, ensure_ascii=False, indent=2)
    
    print(f" Index sauvegardé en JSON: {filename}")

def sauvegarder_index_pickle(index_inverse, filename="index/index.pkl"):
    #Sauvegarde l'index inversé en Pickle
    os.makedirs("index", exist_ok=True)
    with open(filename, 'wb') as f:
        pickle.dump(index_inverse, f)
