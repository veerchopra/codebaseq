"""Ask a natural-language question about an indexed repo; answer cites files."""
import os
import sys

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma

from index import get_embeddings

load_dotenv()

# How many chunks to pull from the vector store. This is the main quality dial.
#
# Too low and the answer misses context that lives in a file the search ranked
# 7th. Too high and you pay for tokens that dilute the prompt: the model has to
# pick the relevant two files out of twelve, and it gets worse at that as the
# list grows. 8 is a reasonable default for code, where a single question
# usually touches 2-4 files and we want their neighbours as backup.
TOP_K = 8

# The system prompt. Two jobs: constrain the model to the retrieved context so
# it doesn't answer from memory of some other codebase, and force citations.
#
# The explicit "say you don't know" instruction matters more than it looks.
# Without it a model handed 8 irrelevant chunks will still produce a confident,
# plausible answer — retrieval failures turn into hallucinations instead of
# visible misses. We want a miss to look like a miss.
SYSTEM_PROMPT = """You are a code assistant answering questions about a specific codebase.

You will be given excerpts from the codebase, each labelled with its file path
and line numbers. Answer the question using ONLY those excerpts.

Rules:
- Cite the file path (and line numbers when useful) for every claim you make.
- If the excerpts don't contain the answer, say so plainly. Do not guess, and
  do not answer from general knowledge of how such code is usually written.
- Prefer quoting or naming the actual functions, classes and variables you see.
- Be concise. Explain what the code does, not what it might do."""


def format_context(docs):
    """Render retrieved chunks into the prompt.

    The file path and line range go in a header above each excerpt rather than
    in a trailing note, because the model reads them as a label for the code
    that follows. That is what lets it cite accurately instead of guessing
    which file a snippet came from.
    """
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        header = f"--- [{i}] {m['source']} (lines {m['start_line']}-{m['end_line']}) ---"
        parts.append(f"{header}\n{d.page_content}")
    return "\n\n".join(parts)


def main():
    if len(sys.argv) < 2:
        sys.exit('usage: python ask.py "your question"')
    question = " ".join(sys.argv[1:])

    chroma_dir = os.getenv("CHROMA_DIR", ".chroma")
    if not os.path.exists(chroma_dir):
        sys.exit(f"no index at {chroma_dir}/ — run: python index.py /path/to/repo")
    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set")

    # The embedding function must match the one used at index time. Chroma
    # stores raw vectors, not the model that produced them, so querying a
    # store built with OpenAI embeddings using a local model would compare
    # vectors from two different spaces and return convincing nonsense.
    store = Chroma(persist_directory=chroma_dir, embedding_function=get_embeddings())

    # Similarity search embeds the question into the same vector space as the
    # chunks and returns the nearest neighbours by cosine distance. Note this
    # is pure semantic matching: asking "where is auth handled" can surface a
    # file that never contains the word "auth", which is the whole point --
    # but it also means an exact identifier search may do worse than grep.
    docs = store.similarity_search(question, k=TOP_K)
    if not docs:
        sys.exit("no chunks retrieved — is the index empty?")

    # Everything the model is allowed to use, as one block. We send it as a
    # user message rather than stuffing it into the system prompt so the
    # system prompt stays stable across queries (better for prompt caching)
    # and the context reads as data, not instructions.
    user_message = (
        f"Here are excerpts from the codebase:\n\n{format_context(docs)}\n\n"
        f"Question: {question}"
    )

    llm = ChatAnthropic(model="claude-opus-5", max_tokens=2000)
    response = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ])

    print(response.content)

    # Print the sources separately from the model's own citations. These are
    # ground truth -- what retrieval actually fed the model -- so if the answer
    # cites something absent from this list, the model invented it.
    print("\n" + "-" * 60)
    print("sources consulted:")
    for src in sorted({d.metadata["source"] for d in docs}):
        lines = sorted(
            (d.metadata["start_line"], d.metadata["end_line"])
            for d in docs if d.metadata["source"] == src
        )
        spans = ", ".join(f"{a}-{b}" for a, b in lines)
        print(f"  {src}  (lines {spans})")


if __name__ == "__main__":
    main()
