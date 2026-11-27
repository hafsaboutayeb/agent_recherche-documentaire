from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.hybrid_search import hybrid_search

# (type, question, sous-chaînes attendues dans la source, nb min de sources distinctes)
TESTS = [
    ("FR->FR", "Quels sont les conseils de base pour se protéger contre l'hameçonnage ?", ["Cybermalveillance"], 1),
    ("FR->FR", "Quelles sont les fonctions du Cadre de cybersécurité du NIST CSF 2.0 ?", ["NIST.CSWP.29", "NIST.SP.1299"], 1),
    ("EN->EN", "What are the phases of a cybersecurity and privacy learning program lifecycle?", ["NIST_SP_800-50r1"], 1),
    ("EN->EN", "How can organizations measure the effectiveness of a cybersecurity awareness campaign?", ["ENISA", "NIST_SP_800-50r1"], 1),
    ("FR->EN", "Comment élaborer un programme de formation et de sensibilisation à la cybersécurité ?", ["english"], 1),
    ("EN->FR", "What are the main recommendations to protect against phishing?", ["french"], 1),
    ("MULTI", "What do the documents say about raising employee awareness of cybersecurity risks?", [""], 2),
    ("HORS-SUJET", "Quelle est la recette de la paella valenciana ?", None, 0),
]

summary = []

for kind, question, expected, min_sources in TESTS:
    print("\n" + "=" * 70)
    print(kind, "|", question)
    results = hybrid_search(question, k=5)

    sources = []
    for doc in results:
        m = doc.metadata
        src = m.get("source", "?")
        sources.append(src)
        print(f"  - {src} | page {m.get('page')} | rerank {m.get('rerank_score')}")

    if expected is None:
        top = results[0].metadata.get("rerank_score") if results else None
        summary.append(f"{kind:11} | meilleur score rerank = {top} (a comparer aux autres tests)")
        continue

    ok_source = any(any(e in s for e in expected) for s in sources)
    ok_multi = len(set(sources)) >= min_sources
    status = "OK" if (ok_source and ok_multi) else "A VERIFIER"
    summary.append(f"{kind:11} | {status} | {len(set(sources))} source(s) distincte(s) | {question[:50]}")

print("\n\n===== RESUME =====")
for line in summary:
    print(line)