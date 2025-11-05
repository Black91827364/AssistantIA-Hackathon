import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Modèle pour embeddings
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


# Fonction pour découper un texte en chunks
def chunk_text(text, chunk_size=1000, separator="\n---ENDDOC---\n"):
    # Sépare d'abord par séparateur si présent
    if separator in text:
        parts = text.split(separator)
    else:
        # Sinon découpe par longueur fixe
        parts = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    return [p.strip() for p in parts if p.strip()]


# Fonction pour générer embeddings
def embed_texts(texts, batch_size=64):
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i:i + batch_size]
        emb = model.encode(batch, convert_to_tensor=False)
        all_embeddings.append(emb)
    return np.vstack(all_embeddings).astype("float32")


# Charger le corpus JSON existant
corpus_path = r"C:\Users\djame\OneDrive\Desktop\Assistant-Administratif\data\corpus.json"
with open(corpus_path, encoding="utf-8") as f:
    corpus = json.load(f)

# Vérifier si le fichier des ressoucrces scrappee ou des pdf existe
scraper_txt_path = r"C:\Users\djame\OneDrive\Desktop\Assistant-Administratif\data\scraper_results.txt"
if os.path.exists(scraper_txt_path):
    with open(scraper_txt_path, encoding="utf-8") as f:
        scraper_text = f.read()
    scraper_chunks = chunk_text(scraper_text)

    # Ajouter les donnes issue des pdf et du scrapping au corpus
    for i, chunk in enumerate(scraper_chunks):
        corpus.append({
            "id": f"scraper_{i + 1}",
            "titre": "Document Scrappé",
            "contenu": chunk,
            "url": "source_scrapper"
        })

# Créer la liste de textes pour embeddings
texts = [doc["contenu"] for doc in corpus]

# Générer embeddings
embeddings = embed_texts(texts)

# Création de l'index FAISS
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Sauvegarde de l'index
faiss.write_index(index, r"C:\Users\djame\OneDrive\Desktop\Assistant-Administratif\data\index.faiss")

# Sauvegarde des métadonnées indiquant ou ce trouves chaque index
metadata = [{"id": doc["id"], "titre": doc["titre"], "url": doc["url"]} for doc in corpus]
with open(r"C:\Users\djame\OneDrive\Desktop\Assistant-Administratif\data\metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)
