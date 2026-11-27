
import streamlit as st
import sys
from pathlib import Path

# Ajouter la racine du projet au chemin Python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.rag_pipeline import ask_question

# Configuration de la page
st.set_page_config(
    page_title="EduResearchAI",
    page_icon="📚",
    layout="wide"
)

# En-tête
st.title("📚 EduResearchAI")
st.subheader("Assistant intelligent de recherche documentaire")
st.write(
    "Posez vos questions et obtenez des réponses "
    "à partir des documents disponibles."
)

st.divider()

# Question utilisateur
question = st.text_area(
    "Saisissez votre question :",
    placeholder="Exemple : Quels sont les objectifs d'un programme de formation en cybersécurité ?",
    height=100
)

# Bouton de recherche
if st.button("🔍 Rechercher", type="primary"):
    if not question.strip():
        st.warning("Veuillez saisir une question.")
    else:
        with st.spinner("Recherche documentaire et génération de la réponse..."):
            try:
                result = ask_question(question)

                st.subheader("💡 Réponse")
                st.markdown(result["answer"])

                st.divider()
                st.subheader("📄 Sources documentaires")

                for source in result["sources"]:
                    with st.expander(
                        f"{source['citation']} — Page {source['page']}"
                    ):
                        st.write("Document :", source["source"])
                        st.write("Page :", source["page"])
                        st.write("Chunk :", source["chunk_index"])

            except Exception as error:
                st.error(f"Une erreur est survenue : {error}")

st.divider()
st.caption("EduResearchAI — Assistant de recherche documentaire basé sur RAG")
