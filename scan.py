"""Walk a repo, filter to source files, report file count and token estimate."""
import os
import sys

import tiktoken

# Directories we never descend into. Pruned during the walk so we don't pay
# the cost of stat-ing everything inside node_modules.
SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    "env", ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist",
    "build", "target", ".next", ".nuxt", ".cache", "vendor", ".idea",
    ".vscode", "site-packages", ".chroma", "coverage", ".gradle",
}

# Dot-directories worth keeping: they hold real config people ask about.
KEEP_DOT_DIRS = {".github", ".gitlab", ".circleci"}

# Lockfiles: machine-generated, enormous, and useless to a reader.
SKIP_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "Pipfile.lock", "Cargo.lock", "composer.lock", "go.sum", "Gemfile.lock",
    "bun.lockb", "uv.lock", ".gitignore", ".dockerignore", ".gitattributes",
}

# Extensions worth indexing: source, config, and docs.
SOURCE_EXTS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".go", ".rs",
    ".java", ".kt", ".scala", ".rb", ".php", ".c", ".h", ".cpp", ".cc",
    ".hpp", ".cs", ".swift", ".m", ".mm", ".sh", ".bash", ".zsh", ".sql",
    ".html", ".css", ".scss", ".sass", ".vue", ".svelte", ".lua", ".pl",
    ".r", ".ex", ".exs", ".erl", ".clj", ".hs", ".ml", ".dart",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".md", ".rst", ".txt",
}

MAX_BYTES = 1_000_000  # skip anything above ~1MB; almost always generated


def is_binary(path):
    """A NUL byte in the first 8KB is the standard heuristic for binary."""
    try:
        with open(path, "rb") as f:
            return b"\0" in f.read(8192)
    except OSError:
        return True


def walk_repo(root):
    """Yield (absolute_path, relative_path) for every indexable source file."""
    for dirpath, dirnames, filenames in os.walk(root):
        # Mutating dirnames in place is what prunes the walk.
        dirnames[:] = [
            d for d in dirnames
            if d not in SKIP_DIRS and (not d.startswith(".") or d in KEEP_DOT_DIRS)
        ]
        for name in sorted(filenames):
            if name in SKIP_FILES:
                continue
            # Dotfiles are skipped unless they carry a known source extension
            # (.env.example -> no ext -> skipped; ci.yml under .github -> kept).
            if name.startswith(".") and os.path.splitext(name)[1].lower() not in SOURCE_EXTS:
                continue
            if os.path.splitext(name)[1].lower() not in SOURCE_EXTS:
                continue
            path = os.path.join(dirpath, name)
            if not os.path.isfile(path) or os.path.islink(path):
                continue
            if os.path.getsize(path) > MAX_BYTES or is_binary(path):
                continue
            yield path, os.path.relpath(path, root)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python scan.py /path/to/repo")
    root = os.path.abspath(os.path.expanduser(sys.argv[1]))
    if not os.path.isdir(root):
        sys.exit(f"not a directory: {root}")

    enc = tiktoken.get_encoding("cl100k_base")
    total_tokens = 0
    by_ext = {}

    for path, rel in walk_repo(root):
        try:
            text = open(path, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        n = len(enc.encode(text, disallowed_special=()))
        total_tokens += n
        ext = os.path.splitext(rel)[1].lower()
        count, toks = by_ext.get(ext, (0, 0))
        by_ext[ext] = (count + 1, toks + n)

    files = sum(c for c, _ in by_ext.values())
    print(f"repo:   {root}")
    print(f"files:  {files}")
    print(f"tokens: {total_tokens:,} (approx)\n")
    for ext, (count, toks) in sorted(by_ext.items(), key=lambda kv: -kv[1][1])[:15]:
        print(f"  {ext or '(none)':<8} {count:>5} files  {toks:>10,} tokens")
    # text-embedding-3-small is $0.02 per 1M tokens.
    print(f"\nembedding cost at $0.02/1M: ${total_tokens / 1_000_000 * 0.02:.4f}")


if __name__ == "__main__":
    main()
