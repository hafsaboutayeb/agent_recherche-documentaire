
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.hybrid_search import hybrid_search


# ==========================================
# CONFIGURATION
# ==========================================

TOP_K = 5
NIST_SOURCE = "data/raw/NIST_SP_800-50r1.pdf"

EVALUATION_CASES = [
    {
        "question": "Quels sont les objectifs d'un programme de formation et de sensibilisation à la cybersécurité ?",
        "expected_pages": [11, 84]
    },
    {
        "question": "Quel est le rôle des managers dans un programme de formation et de sensibilisation à la cybersécurité ?",
        "expected_pages": [23]
    },
    {
        "question": "Quels sont les éléments qui composent un programme de formation en cybersécurité ?",
        "expected_pages": [13]
    },
    {
        "question": "Comment identifier les besoins de formation des employés en cybersécurité ?",
        "expected_pages": [39, 51]
    },
    {
        "question": "Comment évaluer et améliorer un programme de formation en cybersécurité ?",
        "expected_pages": [33, 34, 80]
    }
]


# ==========================================
# NORMALISATION
# ==========================================

def normalize_source(source):
    return str(source).replace("/", "\\").lower()


# ==========================================
# EVALUATION
# ==========================================

def evaluate_recall():

    print("\n===== EVALUATION RECALL@5 =====")

    total_relevant = 0
    total_found = 0
    total_time = 0

    for number, case in enumerate(EVALUATION_CASES, start=1):

        question = case["question"]
        expected_pages = set(case["expected_pages"])

        print("\n" + "=" * 60)
        print("QUESTION", number)
        print(question)

        start = time.perf_counter()

        results = hybrid_search(
            query=question,
            k=TOP_K
        )

        elapsed = time.perf_counter() - start
        total_time += elapsed

        nist_results = [
            doc for doc in results
            if normalize_source(
                doc.metadata.get("source", "")
            ).endswith(normalize_source(NIST_SOURCE))
        ]

        retrieved_pages = {
            doc.metadata.get("page")
            for doc in nist_results
        }

        found = expected_pages.intersection(retrieved_pages)

        recall = (
            len(found) / len(expected_pages)
            if expected_pages else 0
        )

        total_relevant += len(expected_pages)
        total_found += len(found)

        print("Pages attendues :", sorted(expected_pages))
        print("Pages retrouvées :", sorted(retrieved_pages))
        print("Pages pertinentes retrouvées :", sorted(found))
        print("Recall@5 :", f"{recall * 100:.2f}%")
        print("Temps :", f"{elapsed:.2f} secondes")

    # ======================================
    # RESULTATS GLOBAUX
    # ======================================

    global_recall = (
        total_found / total_relevant
        if total_relevant else 0
    )

    print("\n" + "=" * 60)
    print("RESULTATS GLOBAUX")
    print("Nombre de questions :", len(EVALUATION_CASES))
    print("Pages pertinentes attendues :", total_relevant)
    print("Pages pertinentes retrouvées :", total_found)
    print("Recall@5 global :", f"{global_recall * 100:.2f}%")
    print("Temps moyen :", f"{total_time / len(EVALUATION_CASES):.2f} secondes")
    print("\n===== FIN DE L'EVALUATION =====")


if __name__ == "__main__":
    evaluate_recall()
