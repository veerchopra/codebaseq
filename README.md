# codebaseq

Ask questions about a local git repo in natural language and get answers that
cite the files they came from.

Built with LangChain + Chroma + Claude.

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env   # then fill in your API keys

## Usage

    python scan.py /path/to/repo          # what would be indexed
    python index.py /path/to/repo         # build the vector store
    python ask.py "where is authentication handled"

_(Fuller README written once step 4 works.)_
