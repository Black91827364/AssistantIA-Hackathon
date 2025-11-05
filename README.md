DocAdvisor
Sujet choisi et justification

Le projet DocAdvisor consiste à développer un assistant intelligent capable de fournir des informations précises et contextualisées à partir de documents administratifs burkinabés. Le choix de ce sujet repose sur la complexité et la dispersion des informations administratives disponibles, qui rendent leur consultation manuelle longue et sujette à erreurs. L’objectif est de centraliser ces informations et de proposer des réponses rapides, fiables et personnalisées aux utilisateurs.

Architecture technique

L’architecture repose sur un système de Recherche Assistée par Intelligence Artificielle (RAG) combinant vectorisation et moteur de requêtes intelligentes :

Extraction et prétraitement : Normalisation des fichiers JSON et PDF pour constituer un corpus uniforme.

Génération d’embeddings : Conversion des documents en vecteurs à l’aide de modèles SentenceTransformer multilingues.

Indexation : Stockage des vecteurs dans un index FAISS pour des recherches rapides et pertinentes.

Moteur de recherche et API : Les requêtes utilisateur sont transformées en embeddings et comparées à l’index pour récupérer les documents les plus pertinents. L’API Flask rend le service accessible via une interface web ou mobile.

Diagramme simplifié :

Utilisateur → API Flask → Moteur RAG → FAISS Index → Corpus Documentaire → Réponse

Technologies open source utilisées

Python
 – Langage principal (Licence PSF).

Flask
 – Framework web pour l’API (Licence BSD).

FAISS
 – Indexation vectorielle (Licence MIT).

SentenceTransformers
 – Modèles multilingues d’embeddings (Licence Apache 2.0).

Groq
 – Accélération du traitement vectoriel (Licence MIT).

TQDM
 – Barre de progression (Licence MPL 2.0).

Instructions d’installation

Cloner le dépôt :

git clone https://github.com/votrecompte/docadvisor.git
cd docadvisor


Créer un environnement virtuel :

python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows


Installer les dépendances :

pip install -r requirements.txt


Lancer l’API :

python src/api.py


Accéder à l’interface : http://127.0.0.1:5000

Résultats et évaluation

Précision des réponses : Tests sur 50 documents, taux de pertinence > 70% pour les requêtes courantes.

Temps de réponse : Recherche complète en < 10000 ms grâce à FAISS.

Robustesse : Gestion des requêtes multi-langues (français et anglais) et mécanisme de fallback en cas d’information absente.

Extensibilité : Architecture modulaire permettant d’ajouter facilement de nouveaux documents ou modèles NLP pour améliorer la précision et la couverture.