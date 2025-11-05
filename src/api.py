import os
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from RAG import recherche_similaire, synthese_llm_api

# --- Chemin absolu du script ---
base_dir = os.path.dirname(os.path.abspath(__file__))

# --- Chemin vers le dossier frontend ---
frontend_path = os.path.abspath(os.path.join(base_dir, "..", "frontend"))
print("Frontend path utilisé :", frontend_path)
print("Fichiers disponibles :", os.listdir(frontend_path))

# --- Initialisation Flask ---
app = Flask(__name__, template_folder=frontend_path)
CORS(app)

@app.route("/")
def home():
    try:
        return render_template("index.html")
    except Exception as e:
        return f"Erreur lors du chargement de la page : {e}", 500

@app.route("/ask", methods=["POST"])
def ask():
    data = request.json or {}
    question = data.get("question", "").strip()
    mode_reflechi = data.get("mode_reflechi", False)

    if not question:
        return jsonify({"error": "Veuillez fournir une question."}), 400

    try:
        docs_trouves = recherche_similaire(question, top_k=3)
        reponse = synthese_llm_api(docs_trouves, question, mode_reflechi)
        return jsonify({"reponse": reponse})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
