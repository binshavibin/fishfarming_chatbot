import os
import json
import hashlib
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from config import (
    DOCUMENTS_DIR,
    VECTOR_DB_DIR,
    IMAGES_DIR,
    IMAGE_INDEX_FILE,
    MIN_IMAGE_WIDTH,
    MIN_IMAGE_HEIGHT,
    MAX_IMAGES_PER_ANSWER,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    NUM_RETRIEVED_DOCS,
    TEMPERATURE,
    MODEL_NAME,
    EMBEDDING_MODEL,
    GROQ_API_KEY,
)

def get_embeddings():
    """Create local HuggingFace embeddings (Groq has no embedding API)."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def load_documents(directory):
    """Load all PDF documents from the specified directory."""
    documents = []
    if not os.path.exists(directory):
        print(f"Error: Directory '{directory}' does not exist!")
        return documents

    pdf_files = [f for f in os.listdir(directory) if f.endswith('.pdf')]
    if not pdf_files:
        print(f"No PDF files found in '{directory}'")
        return documents

    print(f"Found {len(pdf_files)} PDF file(s)")
    for filename in pdf_files:
        file_path = os.path.join(directory, filename)
        print(f"Loading: {filename}")
        try:
            loader = PyPDFLoader(file_path)
            loaded_docs = loader.load()
            documents.extend(loaded_docs)
            print(f"  ✓ Loaded {len(loaded_docs)} pages")
        except Exception as e:
            print(f"  ✗ Error loading {filename}: {str(e)}")

    print(f"\nTotal documents loaded: {len(documents)} pages")
    return documents

def split_documents(documents):
    """Split documents into smaller chunks for better retrieval."""
    print("\nSplitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")
    return chunks

def create_vector_store(chunks):
    """Create a vector database from document chunks."""
    print("\nCreating vector database...")
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_DIR
    )
    print(f"✓ Vector database created in '{VECTOR_DB_DIR}'")
    return vectorstore

def load_vector_store():
    """Load existing vector database if it exists."""
    if os.path.exists(VECTOR_DB_DIR) and os.listdir(VECTOR_DB_DIR):
        print(f"Loading existing vector database from '{VECTOR_DB_DIR}'...")
        embeddings = get_embeddings()
        vectorstore = Chroma(
            persist_directory=VECTOR_DB_DIR,
            embedding_function=embeddings
        )
        print("✓ Vector database loaded")
        return vectorstore
    return None

def _pdf_key(pdf_path):
    return os.path.basename(pdf_path)

def _load_image_index():
    if os.path.exists(IMAGE_INDEX_FILE):
        with open(IMAGE_INDEX_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def _save_image_index(index):
    os.makedirs(IMAGES_DIR, exist_ok=True)
    with open(IMAGE_INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

def extract_pdf_images(directory=DOCUMENTS_DIR):
    """Extract embedded images from all PDFs into IMAGES_DIR and build an index."""
    import fitz  # PyMuPDF

    os.makedirs(IMAGES_DIR, exist_ok=True)
    index = _load_image_index()
    pdf_files = [
        f for f in os.listdir(directory) if f.lower().endswith(".pdf")
    ]
    if not pdf_files:
        return index

    print("\nExtracting images from PDFs...")
    for filename in pdf_files:
        pdf_path = os.path.join(directory, filename)
        key = _pdf_key(pdf_path)
        fingerprint = f"{os.path.getsize(pdf_path)}"
        if key in index and index[key].get("_fingerprint") == fingerprint:
            print(f"  OK Images already extracted for {filename}")
            continue

        page_map = {}
        try:
            doc = fitz.open(pdf_path)
            total_saved = 0
            for page_num in range(len(doc)):
                page = doc[page_num]
                image_list = page.get_images(full=True)
                saved_for_page = []
                for img_idx, img in enumerate(image_list):
                    xref = img[0]
                    try:
                        pix = fitz.Pixmap(doc, xref)
                        if pix.n > 4:  # CMYK -> RGB
                            pix = fitz.Pixmap(fitz.csRGB, pix)
                        if pix.width < MIN_IMAGE_WIDTH or pix.height < MIN_IMAGE_HEIGHT:
                            continue
                        stem = os.path.splitext(filename)[0]
                        short = hashlib.md5(stem.encode()).hexdigest()[:8]
                        out_name = f"{short}_p{page_num}_{img_idx}.png"
                        out_path = os.path.join(IMAGES_DIR, out_name)
                        pix.save(out_path)
                        saved_for_page.append(out_path.replace("\\", "/"))
                        total_saved += 1
                    except Exception:
                        continue
                if saved_for_page:
                    page_map[str(page_num)] = saved_for_page
            doc.close()
            page_map["_fingerprint"] = fingerprint
            index[key] = page_map
            print(f"  OK {filename}: saved {total_saved} image(s)")
        except Exception as e:
            print(f"  Error extracting images from {filename}: {e}")

    _save_image_index(index)
    print("Image extraction complete")
    return index

def _render_page_image(pdf_path, page_num):
    """Render a full PDF page to an image (for vector diagrams)."""
    import fitz

    os.makedirs(IMAGES_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(pdf_path))[0]
    short = hashlib.md5(stem.encode()).hexdigest()[:8]
    out_name = f"{short}_page_{page_num}.png"
    out_path = os.path.join(IMAGES_DIR, out_name)
    if os.path.exists(out_path):
        return out_path.replace("\\", "/")

    try:
        doc = fitz.open(pdf_path)
        if page_num < 0 or page_num >= len(doc):
            doc.close()
            return None
        page = doc[page_num]
        pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
        pix.save(out_path)
        doc.close()
        return out_path.replace("\\", "/")
    except Exception:
        return None

def get_images_for_sources(source_docs, max_images=MAX_IMAGES_PER_ANSWER):
    """Find relevant PDF images for retrieved source documents."""
    index = _load_image_index()
    if not index:
        index = extract_pdf_images()

    seen = set()
    images = []

    for doc in source_docs:
        source = doc.metadata.get("source", "")
        page = doc.metadata.get("page", None)
        if page is None:
            continue
        key = os.path.basename(source)
        page_key = str(page)

        page_images = []
        if key in index:
            page_images = [
                p for p in index[key].get(page_key, [])
                if isinstance(p, str) and os.path.exists(p)
            ]

        # If no embedded images, render the page (captures vector diagrams)
        if not page_images and source and os.path.exists(source):
            rendered = _render_page_image(source, int(page))
            if rendered:
                page_images = [rendered]

        for path in page_images:
            if path in seen:
                continue
            seen.add(path)
            images.append(path)
            if len(images) >= max_images:
                return images

    return images

def _format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def _retrieval_query(inputs):
    """Build a retrieval query that includes recent chat for follow-ups."""
    question = inputs["question"]
    history = (inputs.get("chat_history") or "").strip()
    if not history:
        return question
    # Keep retrieval focused but aware of prior turns
    return f"Conversation so far:\n{history}\n\nCurrent question: {question}"

def create_qa_chain(vectorstore):
    """Create a question-answering chain using Groq (no langchain.chains)."""
    print("\nSetting up Q&A chain...")
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not found in .env file!")

    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        temperature=TEMPERATURE,
        model_name=MODEL_NAME,
    )
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": NUM_RETRIEVED_DOCS}
    )
    prompt = ChatPromptTemplate.from_template(
        """You are a knowledgeable fish farming expert. Answer the question using the context below
and the previous chat history when relevant (for follow-up questions).
Give a clear, detailed, and descriptive answer. Explain key points thoroughly, include relevant details,
practical guidance, and important considerations from the context. Use well-structured paragraphs.
If diagrams or figures are relevant, briefly mention what they show.
If the answer is not in the context, say you don't know.

Previous chat:
{chat_history}

Context from documents:
{context}

Current question: {question}

Answer:"""
    )

    def run_chain(inputs):
        query = _retrieval_query(inputs)
        docs = retriever.invoke(query)
        answer = (
            prompt
            | llm
            | StrOutputParser()
        ).invoke(
            {
                "context": _format_docs(docs),
                "question": inputs["question"],
                "chat_history": inputs.get("chat_history") or "None",
            }
        )
        return {
            "result": answer,
            "source_documents": docs,
        }

    print("OK Q&A chain ready")
    return run_chain

def ask_question(qa_chain, question, chat_history=""):
    """Ask a question (with optional chat history) and get answer + images."""
    print(f"\nQuestion: {question}")
    print("Searching documents...")
    try:
        result = qa_chain(
            {
                "question": question,
                "chat_history": chat_history or "None",
            }
        )
        sources = result.get("source_documents", [])
        images = get_images_for_sources(sources)
        return {
            "answer": result["result"],
            "sources": sources,
            "images": images,
        }
    except Exception as e:
        return {
            "answer": f"Error: {str(e)}",
            "sources": [],
            "images": [],
        }

def main():
    """Main function to initialize and run the Q&A system."""
    print("=" * 60)
    print("🐟 Fish Farming Q&A System")
    print("=" * 60)

    extract_pdf_images(DOCUMENTS_DIR)

    vectorstore = load_vector_store()
    if vectorstore is None:
        print("\nNo existing database found. Creating new one...")
        documents = load_documents(DOCUMENTS_DIR)
        if not documents:
            print("No documents found! Please add PDF files to the 'data' folder.")
            return
        chunks = split_documents(documents)
        vectorstore = create_vector_store(chunks)

    qa_chain = create_qa_chain(vectorstore)

    print("\n" + "=" * 60)
    print("System ready! Ask your questions (type 'quit' to exit)")
    print("=" * 60)

    while True:
        question = input("\n👤 Your question: ").strip()
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        if not question:
            print("Please enter a question.")
            continue

        result = ask_question(qa_chain, question)
        print("\n" + "-" * 60)
        print("🤖 Answer:")
        print("-" * 60)
        print(result["answer"])
        if result.get("images"):
            print(f"\n🖼️ Related images: {len(result['images'])}")
            for img in result["images"]:
                print(f"  - {img}")
        print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
