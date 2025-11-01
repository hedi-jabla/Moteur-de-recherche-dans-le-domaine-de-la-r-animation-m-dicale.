import os
import pandas as pd
Reanimation_path="C:\\proj\\Reanimation"
def read_file(reanimation_path):
    corpus = {}     
    for filename in os.listdir(reanimation_path):
        if filename.endswith('.txt'):
            encodings = ['utf-8', 'cp1252', 'latin-1', 'iso-8859-1']
            
            for enc in encodings:
                try:
                    with open(os.path.join(reanimation_path, filename), 'r', encoding=enc) as file:
                        contenu = file.read().strip()
                        corpus[filename] = contenu
                    print(f"✅ Fichier chargé : {filename}")
                    break
                    
                except UnicodeDecodeError:
                    continue
    
    return corpus
