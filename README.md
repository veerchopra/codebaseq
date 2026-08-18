# codebaseq

Point it at a local git repo, ask a question in plain English, get an answer
that cites the files it used.

```
$ python ask.py "where is authentication handled"

<Claude's answer, grounded in the excerpts below>

------------------------------------------------------------
sources consulted:
  src/alma/auth/__init__.py  (lines 1-1)
  src/alma/auth/crypto.py  (lines 1-10, 35-50)
  src/alma/auth/google_oauth.py  (lines 45-74)
  src/alma/auth/store.py  (lines 1-17, 20-54)
```

(The `sources consulted` block above is real output from a test run; the
answer text is illustrative.)

Built to learn [LangChain](https://python.langchain.com/): retrieval-augmented
generation over a codebase, with Chroma for vectors and Claude for answers.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env    # then add your API keys
```

You need an `ANTHROPIC_API_KEY` for answering. For embeddings you need either
an `OPENAI_API_KEY` or `EMBEDDING_BACKEND=local` (see below).

## Usage

Three steps: look, index, ask.

```bash
# 1. See what would be indexed, and what it will cost
python scan.py ~/code/myproject

# 2. Chunk it and build the vector store
python index.py ~/code/myproject

# 3. Ask
python ask.py "how does the retry logic work"
```

`scan.py` is a dry run — it walks the repo, applies the filters, and reports
file count, token estimate, and embedding cost, without calling any API.

```
repo:   /Users/veer/code/alma
files:  63
tokens: 78,010 (approx)

  .py         55 files      63,099 tokens
  .html        1 files      10,527 tokens
  .md          1 files       3,613 tokens

embedding cost at $0.02/1M: $0.0015
```

## How it works

**Filtering** (`scan.py`) — walks the tree, pruning `node_modules`, `.git`,
`.venv`, `dist` and friends during traversal rather than after. Drops
lockfiles, files over 1MB, and anything with a NUL byte in its first 8KB (the
usual binary heuristic). Keeps `.github/` — CI config is something people ask
about. On one real repo this takes 8,837 files down to 63.

**Chunking** (`index.py`) — uses LangChain's language-aware splitter, which
breaks on syntax boundaries (`class`, then `def`, then blank lines) instead of
blind character counts, so a chunk usually holds a whole function. 21 languages
are mapped; everything else falls back to generic separators.

Every chunk stores its file path and start/end line numbers as metadata. Line
numbers are recovered by tracking a cursor offset through the original text —
searching *forward* from the previous chunk, so repeated code doesn't match an
earlier identical block.

**Retrieval and answering** (`ask.py`) — embeds the question into the same
vector space as the chunks and takes the 8 nearest neighbours, then hands them
to Claude with the file path and line range labelled above each excerpt.

The retrieval and prompting logic is the part worth reading; it's commented
in detail in `ask.py`.

## Two things that surprise people

**Vector search never says "no match."** It returns the k nearest chunks no
matter how far away they are. Ask about Kubernetes in a repo with no
Kubernetes and you still get 8 chunks back, all irrelevant. Nothing in the
retrieval layer can refuse — so the system prompt carries an explicit
instruction to say when the excerpts don't contain the answer. Without it, a
retrieval miss becomes a confident hallucination.

**Semantic search is not grep.** "Where is auth handled" can find a file that
never contains the string "auth", which is the whole point. The flip side is
that searching for an exact identifier sometimes does *worse* than `grep -r`.
Use the right tool.

## Embeddings: OpenAI or local

Set `EMBEDDING_BACKEND` in `.env`.

|                | `openai` (default)          | `local`                        |
| -------------- | --------------------------- | ------------------------------ |
| Model          | `text-embedding-3-small`    | `all-MiniLM-L6-v2`             |
| Cost           | ~$0.02 / 1M tokens          | free                           |
| Privacy        | code sent to OpenAI         | nothing leaves your machine    |
| Dimensions     | 1536                        | 384                            |
| Quality        | better on code              | trained on general prose       |
| Extra install  | none                        | `pip install sentence-transformers` |

OpenAI is the default: indexing a mid-sized repo costs a fraction of a cent,
and it retrieves noticeably better on code. Use `local` if the code can't
leave your machine — you'll trade some retrieval quality and download ~90MB of
model weights.

If you switch backends, **re-run `index.py`**. Chroma stores raw vectors, not
the model that produced them, so querying an OpenAI-built store with a local
model compares vectors from two different spaces and returns convincing
nonsense.

## Notes and limits

- `index.py` wipes and rebuilds the store on every run. Incremental updates
  aren't implemented — a stale index that silently answers from deleted code
  is a worse failure than a slow rebuild.
- `TOP_K = 8` in `ask.py` is the main quality dial. Raise it for broad
  questions, lower it if answers get diluted.
- One index at a time, in `CHROMA_DIR` (default `.chroma/`). Point it at a
  different repo and the previous index is gone.
- The token estimate uses `tiktoken`, which is exact for OpenAI embedding
  cost and approximate (usually within ~10%) for Claude.
- Local embeddings need `sentence-transformers`, plus `scipy<1.16` — newer
  scipy uses `np.long`, removed in numpy 2. Install the community wrapper,
  not `langchain-huggingface`, which requires langchain-core 1.x and
  conflicts with the pins in `requirements.txt`.

## Layout

```
scan.py    walk and filter a repo; report counts, tokens, cost
index.py   chunk files and embed into Chroma with path + line metadata
ask.py     retrieve top chunks, prompt Claude, print answer + sources
```

About 360 lines total, roughly a seventh of which are comments.
