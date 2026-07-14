# Fish Farming Q&A Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about fish farming, aquaculture practices, and fish diseases using your PDF documents. It returns detailed answers and can show related diagrams and images from those PDFs.

## Features

- **Chat-style UI** built with Streamlit
- **Document Q&A** over PDFs in the `data/` folder
- **Descriptive answers** grounded in your source documents
- **Related images/diagrams** extracted from matching PDF pages
- **Conversation memory** kept in the session until page refresh
- **Clear chat** button in the sidebar

## How it works

1. PDFs in `data/` are loaded and split into text chunks.
2. Chunks are embedded locally (`sentence-transformers`) and stored in ChromaDB (`db/`).
3. Images are extracted from the PDFs into `images/` and indexed by page.
4. When you ask a question, relevant chunks are retrieved and sent to Groq (Llama) with chat history.
5. Matching page images are shown with the answer when available.

## Project structure

```
fish_farming/
├── app.py              # Streamlit chatbot UI
├── main.py             # RAG pipeline (load, embed, retrieve, answer, images)
├── config.py           # Settings and paths
├── requirements.txt    # Python dependencies
├── .env                # GROQ_API_KEY (not committed)
├── data/               # Put your PDF documents here
├── db/                 # Chroma vector store (auto-created)
└── images/             # Extracted PDF images (auto-created)
```

## Requirements

- Python 3.10+
- A [Groq](https://console.groq.com/) API key

## Setup

1. **Clone / open the project** and create a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

2. **Install dependencies:**

```bash
pip install -r requirements.txt
```

3. **Add your API key** in a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

4. **Add PDF files** to the `data/` folder (farming guides, disease manuals, equipment docs, etc.).

## Run

**Chat UI (recommended):**

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (usually `http://localhost:8501`).

**CLI mode:**

```bash
python main.py
```

Type a question at the prompt, or `quit` to exit.

## First run notes

- The first run downloads the embedding model and may build the vector database — this can take several minutes.
- Image extraction from large PDFs also runs once and is reused afterward.
- If you add or change PDFs, delete the `db/` folder (and optionally `images/`) so the index is rebuilt on the next start.

## Configuration

Edit `config.py` to tune behavior:

| Setting | Description |
|--------|-------------|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | How documents are split |
| `NUM_RETRIEVED_DOCS` | How many chunks are used per answer |
| `TEMPERATURE` | Answer creativity (higher = more varied) |
| `MODEL_NAME` | Groq chat model |
| `MAX_IMAGES_PER_ANSWER` | Max diagrams shown with a reply |

## Tech stack

- **Streamlit** — chatbot interface
- **LangChain** — document loading, splitting, prompting
- **ChromaDB** — vector store
- **HuggingFace embeddings** — local `all-MiniLM-L6-v2`
- **Groq** — LLM (`llama-3.3-70b-versatile`)
- **PyMuPDF** — PDF image extraction

## License

For personal / educational use unless otherwise specified.
