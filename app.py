import streamlit as st
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="FAQ Assistant",
    page_icon="🤖",
    layout="centered"
)


# -----------------------------
# Load FAQ Dataset
# -----------------------------
with open("faqs.json", "r", encoding="utf-8") as file:
    faqs = json.load(file)

questions = [faq["question"] for faq in faqs]
answers = [faq["answer"] for faq in faqs]


# -----------------------------
# TF-IDF Vectorization
# -----------------------------
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(questions)


# -----------------------------
# Find Best Answer
# -----------------------------
def get_answer(user_question):

    user_vector = vectorizer.transform([user_question])

    similarities = cosine_similarity(
        user_vector,
        faq_vectors
    )[0]

    best_match = similarities.argmax()
    best_score = similarities[best_match]

    if best_score < 0.25:
        return (
            "Sorry, I couldn't find a relevant answer "
            "to your question.",
            best_score
        )

    return answers[best_match], best_score


# -----------------------------
# Header
# -----------------------------
st.title("🤖 FAQ Assistant")

st.caption(
    "An NLP-powered chatbot that finds the most relevant "
    "answer using TF-IDF and Cosine Similarity."
)

st.divider()


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:

    st.header("📌 About")

    st.write(
        "This chatbot matches your question with "
        "the most similar FAQ from the knowledge base."
    )

    st.divider()

    st.subheader("🧠 Technology")

    st.write("• Python")
    st.write("• Streamlit")
    st.write("• TF-IDF")
    st.write("• Cosine Similarity")
    st.write("• Scikit-learn")

    st.divider()

    st.write(f"📚 FAQs available: {len(faqs)}")


# -----------------------------
# Chat Input
# -----------------------------
user_question = st.text_input(
    "💬 Ask your question",
    placeholder="Example: I forgot my password..."
)


# -----------------------------
# Ask Button
# -----------------------------
if st.button("Ask Assistant 🤖", use_container_width=True):

    if user_question.strip():

        answer, score = get_answer(user_question)

        st.subheader("🤖 Assistant")

        st.info(answer)

        if score >= 0.25:
            st.caption(
                f"🔎 Match confidence: {score:.2f}"
            )

    else:

        st.warning(
            "Please enter a question before asking."
        )


# -----------------------------
# Footer
# -----------------------------
st.divider()

st.caption(
    "Built with Python • NLP • Streamlit"
)