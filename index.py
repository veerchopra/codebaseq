"""Chunk source files and index them into Chroma with path + line metadata."""
import os
import shutil
import sys

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from scan import walk_repo

load_dotenv()

CHUNK_SIZE = 1200      # characters, not tokens — roughly 300 tokens of code
CHUNK_OVERLAP = 150    # carries context across a split so definitions survive

# Map file extensions to LangChain's language-aware splitters. These split on
# real syntax boundaries (class, def, function) instead of blind character
# counts, so a chunk is far more likely to hold a whole function.
EXT_TO_LANGUAGE = {
    ".py": Language.PYTHON, ".js": Language.JS, ".jsx": Language.JS,
    ".ts": Language.TS, ".tsx": Language.TS, ".mjs": Language.JS,
    ".cjs": Language.JS, ".go": Language.GO, ".rs": Language.RUST,
    ".java": Language.JAVA, ".kt": Language.KOTLIN, ".scala": Language.SCALA,
    ".rb": Language.RUBY, ".php": Language.PHP, ".c": Language.C,
    ".h": Language.C, ".cpp": Language.CPP, ".cc": Language.CPP,
    ".hpp": Language.CPP, ".cs": Language.CSHARP, ".swift": Language.SWIFT,
    ".html": Language.HTML, ".md": Language.MARKDOWN,
    ".rst": Language.RST, ".lua": Language.LUA, ".pl": Language.PERL,
    ".ex": Language.ELIXIR, ".exs": Language.ELIXIR, ".hs": Language.HASKELL,
}

_splitters = {}


def get_splitter(ext):
    """One splitter per extension, built lazily and reused."""
    if ext not in _splitters:
        language = EXT_TO_LANGUAGE.get(ext)
        if language:
            _splitters[ext] = RecursiveCharacterTextSplitter.from_language(
                language, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
            )
        else:
            # Config files, plain text: fall back to generic separators.
            _splitters[ext] = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
            )
    return _splitters[ext]


def get_embeddings():
    """OpenAI by default; sentence-transformers when EMBEDDING_BACKEND=local."""
    backend = os.getenv("EMBEDDING_BACKEND", "openai").lower()
    if backend == "local":
        # Community wrapper, not langchain-huggingface: the latter now requires
        # langchain-core 1.x, which conflicts with the 0.3.x line pinned here.
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set (or use EMBEDDING_BACKEND=local)")
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model="text-embedding-3-small")


def chunk_file(path, rel):
    """Split one file into Documents carrying path and line-range metadata."""
    try:
        text = open(path, encoding="utf-8", errors="ignore").read()
    except OSError:
        return []
    if not text.strip():
        return []

    ext = os.path.splitext(rel)[1].lower()
    pieces = get_splitter(ext).split_text(text)

    docs = []
    cursor = 0  # byte offset into `text`, so we can recover line numbers
    for piece in pieces:
        # Locate this chunk in the original file. The splitter strips
        # whitespace, so find() from the cursor is how we map back to an
        # offset; if it fails we fall back to the cursor itself.
        found = text.find(piece, cursor)
        if found == -1:
            found = text.find(piece)
        if found == -1:
            found = cursor
        # Line numbers are 1-based: count newlines before the chunk starts.
        start_line = text.count("\n", 0, found) + 1
        end_line = start_line + piece.count("\n")
        cursor = found + len(piece)

        docs.append(Document(
            page_content=piece,
            metadata={"source": rel, "start_line": start_line, "end_line": end_line},
        ))
    return docs


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python index.py /path/to/repo")
    root = os.path.abspath(os.path.expanduser(sys.argv[1]))
    if not os.path.isdir(root):
        sys.exit(f"not a directory: {root}")

    chroma_dir = os.getenv("CHROMA_DIR", ".chroma")
    # Rebuild from scratch: incremental updates aren't in scope, and a stale
    # store silently answering from deleted code is worse than a slow rebuild.
    if os.path.exists(chroma_dir):
        shutil.rmtree(chroma_dir)

    docs = []
    files = 0
    for path, rel in walk_repo(root):
        file_docs = chunk_file(path, rel)
        if file_docs:
            files += 1
            docs.extend(file_docs)

    if not docs:
        sys.exit("no indexable files found")

    print(f"{files} files -> {len(docs)} chunks; embedding...")
    store = Chroma.from_documents(
        documents=docs,
        embedding=get_embeddings(),
        persist_directory=chroma_dir,
    )
    print(f"indexed {store._collection.count()} chunks into {chroma_dir}/")


if __name__ == "__main__":
    main()
