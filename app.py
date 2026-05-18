import streamlit as st

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from utils.pdf_handler import extract_text_from_pdf
from utils.text_splitter import get_text_chunks
from utils.embeddings import create_vector_store
from utils.qa_chain import get_response

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="ResearchGPT Pro",
    page_icon="📚",
    layout="wide"
)

# ---------------- SESSION STATE ---------------- #

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------- SIDEBAR ---------------- #

with st.sidebar:

    st.title("📚 ResearchGPT Pro")

    st.markdown("---")

    uploaded_files = st.file_uploader(
        "Upload PDF Files",
        type="pdf",
        accept_multiple_files=True
    )

    st.markdown("---")

    st.subheader("⚡ AI Features")

    summary_btn = st.button("📄 Generate Summary")

    notes_btn = st.button("📝 Generate Notes")

    interview_btn = st.button("🎯 Interview Questions")

    resume_btn = st.button("💼 Resume Analysis")

    st.markdown("---")

    st.markdown(
        "Built with ❤️ using Streamlit + RAG + DeepSeek"
    )

# ---------------- MAIN TITLE ---------------- #

st.title("🤖 AI Research & Document Assistant")

st.markdown(
    "Upload documents and ask intelligent questions using AI."
)

# ---------------- PROCESS PDFs ---------------- #

all_text = ""

if uploaded_files:

    with st.spinner("Processing PDFs..."):

        for pdf in uploaded_files:

            raw_text = extract_text_from_pdf(pdf)

            all_text += raw_text

        text_chunks = get_text_chunks(all_text)

        create_vector_store(text_chunks)

    st.success("✅ PDFs Processed Successfully!")

# ---------------- LOAD VECTOR DB ---------------- #

def load_vectorstore():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return db

# ---------------- AI FEATURE BUTTONS ---------------- #

if uploaded_files:

    db = load_vectorstore()

    if summary_btn:

        with st.spinner("Generating Summary..."):

            docs = db.similarity_search("Summarize the document")

            context = "\n".join(
                [doc.page_content for doc in docs]
            )

            prompt = f"""
            Generate a detailed summary of this document.

            Context:
            {context}
            """

            response = get_response(prompt)

            st.subheader("📄 AI Summary")

            st.write(response)

    if notes_btn:

        with st.spinner("Generating Notes..."):

            docs = db.similarity_search("Important notes")

            context = "\n".join(
                [doc.page_content for doc in docs]
            )

            prompt = f"""
            Create easy study notes from this document.

            Context:
            {context}
            """

            response = get_response(prompt)

            st.subheader("📝 AI Notes")

            st.write(response)

    if interview_btn:

        with st.spinner("Generating Questions..."):

            docs = db.similarity_search("Interview questions")

            context = "\n".join(
                [doc.page_content for doc in docs]
            )

            prompt = f"""
            Generate interview questions from this document.

            Context:
            {context}
            """

            response = get_response(prompt)

            st.subheader("🎯 Interview Questions")

            st.write(response)

    if resume_btn:

        with st.spinner("Analyzing Resume..."):

            docs = db.similarity_search("Resume analysis")

            context = "\n".join(
                [doc.page_content for doc in docs]
            )

            prompt = f"""
            Analyze this resume and suggest improvements.

            Context:
            {context}
            """

            response = get_response(prompt)

            st.subheader("💼 Resume Analysis")

            st.write(response)

# ---------------- CHAT SECTION ---------------- #

st.markdown("---")

st.subheader("💬 Chat With Your Documents")

user_question = st.chat_input(
    "Ask anything from the uploaded PDFs..."
)

if user_question and uploaded_files:

    st.session_state.chat_history.append(
        ("You", user_question)
    )

    db = load_vectorstore()

    with st.spinner("Thinking..."):

        docs = db.similarity_search(user_question)

        context = "\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
        Answer the question using the context below.

        Context:
        {context}

        Question:
        {user_question}
        """

        response = get_response(prompt)

    st.session_state.chat_history.append(
        ("AI", response)
    )

# ---------------- DISPLAY CHAT HISTORY ---------------- #

for role, message in st.session_state.chat_history:

    if role == "You":

        with st.chat_message("user"):

            st.write(message)

    else:

        with st.chat_message("assistant"):

            st.write(message)