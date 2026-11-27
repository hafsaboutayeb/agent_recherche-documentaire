
from pathlib import Path
import sys

# Ajouter le dossier principal du projet
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.hybrid_search import hybrid_search

questions = [
    "Quels sont les éléments qui composent un programme de formation en cybersécurité ?",
    "Comment identifier les besoins de formation des employés en cybersécurité ?",
    "Comment évaluer et améliorer un programme de formation en cybersécurité ?"
]

for question in questions:

    print("\n" + "=" * 70)
    print("QUESTION :", question)
    print("=" * 70)

    results = hybrid_search(question, k=5)

    for doc in results:
        print("\nPage :", doc.metadata.get("page"))
        print("Chunk :", doc.metadata.get("chunk_index"))
        print(doc.page_content[:900])
