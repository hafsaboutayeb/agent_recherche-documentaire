# EduResearchAI
## Assistant intelligent de recherche documentaire basé sur RAG

### 1. Présentation

EduResearchAI est un assistant de recherche documentaire. L'utilisateur pose une question en français ou en anglais ; le système retrouve les passages pertinents dans un corpus de documents institutionnels sur la sensibilisation et la cybersécurité, puis génère une réponse fondée sur ces passages, avec des sources.

Ce n'est pas un chatbot généraliste : les réponses doivent s'appuyer sur le corpus, et le système doit s'abstenir lorsque l'information n'y figure pas.

### 2. Architecture

1. Ingestion des documents (PDF, DOCX, TXT, MD, HTML, CSV) avec conservation des métadonnées (source, type, page).
2. Découpage en chunks (800 tokens, chevauchement de 100).
3. Embeddings multilingues : FastEmbed, `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions).
4. Stockage vectoriel : ChromaDB (collection `edu_research_onnx`).
5. Recherche hybride : dense (ChromaDB) + lexicale (BM25), fusionnées par Reciprocal Rank Fusion (20 candidats, constante 60).
6. Reranking : `BAAI/bge-reranker-v2-m3` (FastEmbed, ONNX).
7. Génération : API OpenAI Responses, avec consigne de n'utiliser que le contexte fourni, de citer les passages et de s'abstenir si l'information est absente.
8. Interface : Streamlit.

### 3. Technologies

| Technologie | Utilisation |
|---|---|
| Python 3.11 | Développement |
| LangChain | Gestion documentaire |
| FastEmbed / ONNX Runtime | Embeddings et reranking |
| ChromaDB | Stockage vectoriel |
| BM25 | Recherche lexicale |
| OpenAI API | Génération des réponses |
| Streamlit | Interface utilisateur |

### 4. Corpus

Cinq documents institutionnels, 257 chunks indexés :

| Langue | Document | Chunks |
|---|---|---:|
| Anglais | NIST SP 800-50 Rev. 1 : Building a Cybersecurity and Privacy Learning Program | 89 |
| Anglais | ENISA : Raising Awareness of Cybersecurity | 63 |
| Français | Cybermalveillance.gouv.fr : Kit de sensibilisation | 45 |
| Français | NIST Cybersecurity Framework 2.0 (traduction française) | 48 |
| Français | NIST CSF 2.0 : guide de ressources et de présentation (traduction française) | 12 |

Fichiers dans `data/raw/english/` et `data/raw/french/`. Les fichiers `data/raw/test.*` sont des fichiers de test de formats : ils ne sont pas indexés.

### 5. Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Créer un fichier `.env` à la racine avec la clé API OpenAI (`OPENAI_API_KEY`) et, si besoin, le nom du modèle (`OPENAI_MODEL`). Ne jamais publier ce fichier.

**Premier lancement :** les modèles sont téléchargés automatiquement (environ 250 Mo pour les embeddings, environ 1,5 Go pour le reranker). Cela peut prendre plusieurs dizaines de minutes ; ils sont ensuite mis en cache.

### 6. Indexation du corpus

```powershell
python tests\test_ingest_all.py
```

Ce script parcourt récursivement les sous-dossiers de `data/raw/` (les fichiers placés directement dans `data/raw/` sont ignorés), découpe les documents et les enregistre dans ChromaDB (`vectorstore/chroma_db`). Si la base contient déjà des données, vérifier son contenu avant de relancer l'ingestion.

### 7. Lancement de l'application

```powershell
streamlit run app\streamlit_app.py
```

L'application s'ouvre sur `http://localhost:8501`. L'utilisateur saisit une question, puis consulte la réponse et les sources (document, page, chunk).

### 8. Tests réalisés

Tests effectués sur le corpus actuel (résultats observés) :

| Test | Résultat |
|---|---|
| Contenu de ChromaDB | 257 chunks, 5 sources, aucun doublon |
| Recherche : 8 questions (FR→FR, EN→EN, FR→EN, EN→FR, multi-documents, hors sujet) | Sources pertinentes dans le top 5 pour les 7 questions du corpus |
| Génération (question en français) | Réponse cohérente avec sources |
| Abstention (question hors sujet) | Message d'abstention renvoyé |
| Interface Streamlit (question en français) | Réponse et 5 sources affichées |

Évaluation historique (corpus d'un seul document, NIST SP 800-50 Rev. 1) : sur 5 questions, les 9 pages attendues étaient dans le top 5 (Recall@5 = 100 %). Ce résultat ne s'applique pas au corpus actuel.

**Ces résultats portent sur de très petits jeux de questions. Ils montrent que le système fonctionne, pas qu'il est performant de manière générale.**

Scripts disponibles dans `tests/` : ce sont des scripts Python autonomes à lancer avec `python tests\<nom>.py` (pytest ne les collecte pas).

### 9. Structure du projet

```text
agent_recherche-documentaire/
├── app/
│   ├── ingestion/        (document_loader.py, text_splitter.py)
│   ├── retrieval/        (embeddings.py, vector_store.py, hybrid_search.py, reranker.py)
│   ├── generation/       (llm.py)
│   ├── evaluation/
│   ├── rag_pipeline.py
│   └── streamlit_app.py
├── data/raw/
│   ├── english/
│   └── french/
├── tests/
├── vectorstore/chroma_db/
├── requirements.txt
└── README.md
```

### 10. Limites connues

- **Recherche multilingue croisée moins fiable :** pour une question en français sur un sujet traité par un document anglais, les scores du reranker sont faibles (maximum 0,37 dans notre test) et le document le plus pertinent (NIST SP 800-50 Rev. 1) n'est pas remonté.
- **Citations non vérifiées :** elles sont demandées au modèle par prompt, mais le pipeline ne contrôle pas que les numéros cités existent. Le modèle ne cite pas toujours chaque affirmation.
- **Sources affichées :** l'interface liste les passages retrouvés, pas uniquement ceux cités dans la réponse.
- **Abstention :** la recherche renvoie toujours des passages, même hors sujet ; l'abstention dépend du modèle de langage. Aucun seuil de score n'est appliqué.
- **Performances :** l'index BM25 est reconstruit à chaque requête.
- **Évaluation limitée :** peu de questions testées, aucune mesure systématique de la fidélité des réponses.
- **Nom de fichier :** `NIST.CSWP.29.fre.pdf.pdf` (double extension), conservé tel quel pour éviter une ré-indexation.

### 11. Perspectives

- Élargir le jeu de questions d'évaluation (français et anglais).
- Vérifier automatiquement les citations et n'afficher que les sources citées.
- Ajouter un seuil de score du reranker pour l'abstention.
- Mettre en cache l'index BM25.
- Ajouter des tests automatisés (pytest).
## Bilan de la version livrée

### Opérationnel (vérifié par exécution)
- Ingestion récursive de 5 PDF (2 EN, 3 FR) : 213 pages extraites, 257 chunks, 5 sources dans ChromaDB.
- Recherche hybride (dense + BM25 + RRF) avec reranker BGE : sources pertinentes dans le top 5 pour 7 questions du corpus (FR→FR, EN→EN, FR→EN, EN→FR, multi-documents).
- Génération OpenAI avec passages numérotés : réponse cohérente sur une question en français (phishing) et sur une question sur le NIST CSF 2.0 dans Streamlit.
- Abstention : message d'abstention renvoyé pour une question hors sujet (paella) en pipeline.
- Interface Streamlit : réponse et 5 sources (document, page, chunk) affichées sans erreur.

### Limites
- Jeu de test très petit (8 questions de recherche, 2 de génération) : ces résultats montrent que le système fonctionne, pas qu'il est performant de manière générale.
- Recherche croisée FR→EN moins fiable : scores du reranker faibles (max 0,37) et le NIST SP 800-50r1 n'est pas remonté pour la question de formation.
- Citations demandées par prompt, non vérifiées par le pipeline ; le modèle ne cite pas toujours chaque affirmation.
- L'interface liste les passages retrouvés, pas seulement ceux cités.
- Abstention gérée uniquement par le modèle de langage (aucun seuil de score), testée sur une seule question hors sujet.
- Index BM25 reconstruit à chaque requête.
- Pas de tests automatisés (scripts autonomes, pytest ne les collecte pas).
- Fichier `NIST.CSWP.29.fre.pdf.pdf` (double extension) conservé pour éviter une ré-indexation.
## Bilan de la version livrée

### Opérationnel (vérifié par exécution)
- Ingestion récursive de 5 PDF (2 EN, 3 FR) : 213 pages extraites, 257 chunks, 5 sources dans ChromaDB.
- Recherche hybride (dense + BM25 + RRF) avec reranker BGE : sources pertinentes dans le top 5 pour 7 questions du corpus (FR→FR, EN→EN, FR→EN, EN→FR, multi-documents).
- Génération OpenAI avec passages numérotés : réponse cohérente sur une question en français (phishing) et sur une question sur le NIST CSF 2.0 dans Streamlit.
- Interface Streamlit, question en anglais : réponse en anglais avec citations [1] à [5] et 5 sources issues d'ENISA.
- Interface Streamlit, question hors sujet : message d'abstention affiché.

### Limites
- Jeu de test très petit (8 questions de recherche, 2 de génération) : ces résultats montrent que le système fonctionne, pas qu'il est performant de manière générale.
- Recherche croisée FR→EN moins fiable : scores du reranker faibles (max 0,37) et le NIST SP 800-50r1 n'est pas remonté pour la question de formation.
- Citations demandées par prompt, non vérifiées par le pipeline ; le modèle ne cite pas toujours chaque affirmation.
- L'interface liste les passages retrouvés, pas seulement ceux cités.
- En cas d'abstention, l'interface affiche quand même les 5 passages retrouvés, qui ne sont pas pertinents pour la question.
- Abstention gérée uniquement par le modèle de langage (aucun seuil de score), testée sur une seule question hors sujet.
- Index BM25 reconstruit à chaque requête.
- Pas de tests automatisés (scripts autonomes, pytest ne les collecte pas).
- Fichier `NIST.CSWP.29.fre.pdf.pdf` (double extension) conservé pour éviter une ré-indexation.
