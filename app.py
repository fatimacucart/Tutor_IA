import os
import streamlit as st
import tempfile
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings # Obligatorio en 0.3
from langchain_community.vectorstores import FAISS
# Esta es la línea que te falla, asegúrate de que sea exactamente así:
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import RetrievalQA

# CONFIG STREAMLIT
st.set_page_config(page_title="Tutor RAG 📚", page_icon="📚")
st.title("📚🤖 Tutor Académico con PDFs (RAG)")

#load_dotenv()

# API KEY GROQ
st.sidebar.header("🔐 Configuración")
api_key_input = st.sidebar.text_input("Introduce tu Groq API Key:", type="password")
groq_api_key = api_key_input or os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.warning("⚠️ Introduce tu API Key para continuar.")
    st.stop()

# FUNCIÓN: CARGAR PDFs mejorada
def load_pdfs(files):
    docs = []
    for file in files:
        # Usamos tempfile para evitar problemas de permisos en diferentes OS
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file.getbuffer())
            file_path = tmp_file.name
        
        loader = PyPDFLoader(file_path)
        docs.extend(loader.load())
        os.remove(file_path) # Limpiar archivo temporal
    return docs

# FUNCIÓN: CREAR VECTORSTORE
@st.cache_resource
def build_vectorstore(_documents): # Agregamos _ para que streamlit no intente hashear los docs
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(_documents)
    
    # Usamos el nuevo paquete langchain-huggingface
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_documents(chunks, embeddings)
    return db

# SUBIDA DE PDFs
uploaded_files = st.file_uploader("📂 Sube tus apuntes en PDF", type=["pdf"], accept_multiple_files=True)

db = None
if uploaded_files:
    with st.spinner("📌 Indexando PDFs..."):
        docs = load_pdfs(uploaded_files)
        db = build_vectorstore(docs)
    st.success(f"✅ {len(uploaded_files)} PDFs cargados correctamente.")

# PREGUNTAS
st.divider()
question = st.text_input("💬 Haz una pregunta sobre tus apuntes:")

if st.button("Preguntar 🤖"):
    if not db:
        st.warning("Primero sube al menos un PDF.")
        st.stop()
    if not question:
        st.warning("Escribe una pregunta.")
        st.stop()

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name="llama-3.3-70b-versatile",
        temperature=0.1
    )

    # RAG Chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=db.as_retriever(search_kwargs={"k": 4}),
        return_source_documents=True,
        chain_type="stuff"
    )

    with st.spinner("🧠 Buscando en tus apuntes..."):
        # Ajustamos el prompt dentro de la consulta para mejor precisión
        input_data = {"query": f"Responde basándote solo en los documentos. Pregunta: {question}"}
        result = qa_chain.invoke(input_data) # invoke es el método estándar ahora

    st.subheader("✅ Respuesta")
    st.write(result["result"])

    st.subheader("📌 Fuentes consultadas")
    for i, doc in enumerate(result["source_documents"], 1):
        # Intentamos obtener un nombre de archivo más limpio
        source_name = os.path.basename(doc.metadata.get("source", "Archivo"))
        page = doc.metadata.get("page", 0)
        st.markdown(f"**Doc {i}:** {source_name} | **Pág:** {page + 1}")
        st.caption(doc.page_content[:300] + "...")
