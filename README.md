# 🤖 Chatbot intelligent – Analyse de documents

Application de questions-réponses sur vos documents (RAG), qui s'exécute en local avec Streamlit, ChromaDB et Ollama.

## ✨ Fonctionnalités

- Import de fichiers **PDF, DOCX, TXT, CSV et XLSX**
- Recherche hybride : filtres (année, pays), similarité sémantique et mots-clés
- Enrichissement des questions en français avec des termes anglais (pays, consommation d'eau)
- Réponses en streaming, avec les sources consultées
- Choix du modèle Ollama et du nombre de passages
- Base vectorielle persistante, avec suppression document par document

## 🏗️ Fonctionnement

1. Le texte est extrait puis découpé en passages (une ligne = un passage pour les tableaux).
2. Les passages sont vectorisés avec `all-MiniLM-L6-v2` et stockés dans ChromaDB.
3. Les passages les plus pertinents sont envoyés au modèle Ollama, qui rédige la réponse.

## 📋 Prérequis

- Python 3.10 ou plus récent
- [Ollama](https://ollama.com) installé et démarré
- Une connexion Internet pour l'installation et le premier téléchargement des modèles

## 🚀 Installation

```bash
git clone https://github.com/<votre-utilisateur>/<votre-depot>.git
cd <votre-depot>

python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

pip install -r requirements.txt
ollama pull llama3.2:3b
```

## ▶️ Lancement

```bash
streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501.

## 💡 Utilisation

1. Importez vos documents.
2. Cliquez sur **Analyser les documents**.
3. Posez vos questions, par exemple : *« Quelle est la consommation d'eau au Maroc en 2020 ? »* (si vos documents contiennent cette donnée).

## 📁 Structure

```
.
├── app.py              # Application Streamlit
├── requirements.txt    # Dépendances
├── README.md
└── chroma_db/          # Base vectorielle (générée, non versionnée)
```

Ajoutez un fichier `.gitignore` contenant :

```
venv/
chroma_db/
__pycache__/
```

## ⚠️ Limites

- Seuls les passages retrouvés sont lus : les totaux ou moyennes sur un tableau entier ne sont pas fiables.
- Les PDF scannés (images) ne sont pas pris en charge (pas d'OCR).
- Le dictionnaire français-anglais est limité.
- Réimporter un fichier du même nom remplace l'ancienne version.
- Les réponses du modèle sont à vérifier à partir des sources affichées.
