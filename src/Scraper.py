# rag_mistral_api_optimise.py
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import requests

# --- FAISS & embeddings ---
embedding_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

with open("data/corpus.json", "r", encoding="utf-8") as f:
    corpus = json.load(f)

index = faiss.read_index("data/index.faiss")


# --- Recherche par similarité ---
def recherche_similaire(question, top_k=5):
    q_emb = embedding_model.encode([question]).astype("float32")
    distances, indices = index.search(q_emb, top_k)
    results = [corpus[i] for i in indices[0]]
    return results


# --- Appel API Mistral ---
HUGGINGFACE_API_URL = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct"
HUGGINGFACE_API_TOKEN = "YOUR_HF_API_KEY_HERE"  # Remplacer par votre clé


def query_mistral(prompt, max_tokens=300):
    headers = {"Authorization": f"Bearer {HUGGINGFACE_API_TOKEN}"}
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_tokens}}
    response = requests.post(HUGGINGFACE_API_URL, headers=headers, json=payload)
    if response.status_code == 200:
        return response.json()[0]["generated_text"]
    else:
        return f"Erreur API : {response.status_code} - {response.text}"


# --- Construction du prompt optimisé ---
def build_prompt(question, docs, max_context_chars=3000):
    """
    Concatène les textes récupérés, tronque si trop long pour l'API.
    """
    context_list = []
    total_chars = 0

    for d in docs:
        snippet = f"Source ({d['url']}): {d['contenu']}\n"
        if total_chars + len(snippet) > max_context_chars:
            break
        context_list.append(snippet)
        total_chars += len(snippet)

    context = "\n".join(context_list)
    prompt = (
        "Réponds à la question en utilisant uniquement les informations ci-dessous. "
        "Cite les sources à chaque fois.\n\n"
        f"{context}\n\n"
        f"Question: {question}\nRéponse:"
    )
    return prompt


# --- Boucle console ---
print("=== Assistant administratif Burkina Faso (Mistral API Optimisé) ===")
print("Tape 'exit' ou 'quit' pour quitter.\n")

while True:
    question = input("Pose ta question : ")
    if question.lower() in ["exit", "quit"]:
        break

    docs = recherche_similaire(question)
    prompt = build_prompt(question, docs)
    answer = query_mistral(prompt)

    print("\n--- Réponse générée ---")
    print(answer)
    print("-----------------------\n")

