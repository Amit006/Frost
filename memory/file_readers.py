"""Turn local files into plain text, and decide which files Frost may touch.

Readers are deliberately small: plain text and code, Markdown, PDF (pypdf),
and .docx when python-docx is installed. Anything else is skipped.
"""
from __future__ import annotations

import fnmatch
from pathlib import Path

from core.logging_setup import get_logger

logger = get_logger(__name__)

TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml", ".html", ".htm",
    ".py", ".ipynb", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt", ".go", ".rs",
    ".c", ".h", ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift", ".scala",
    ".sql", ".sh", ".ps1", ".bat", ".css", ".scss", ".vue", ".svelte",
}
PDF_EXTENSIONS = {".pdf"}
DOCX_EXTENSIONS = {".docx"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | PDF_EXTENSIONS | DOCX_EXTENSIONS

# Never read or index these, wherever they live.
SECRET_NAME_PATTERNS = (
    ".env", ".env.*", "*.env",
    "*.key", "*.pem", "*.pfx", "*.p12", "*.crt", "*.keystore", "*.jks",
    "id_rsa*", "id_ed25519*", "id_ecdsa*", "*.ppk",
    "credentials*.json", "token*.json", "client_secret*.json", "secrets.*",
    "*.kdbx", "*.kdb", "*.1pux", "*.agilekeychain",
    "*password*", "*passwd*",
)
SKIP_DIR_NAMES = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "env",
    "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox",
    "dist", "build", ".next", ".cache", ".idea", ".vscode",
    "site-packages", "AppData", "$Recycle.Bin", ".ssh", ".gnupg", ".aws",
    "faiss_index",
}


def is_secret_name(path: Path) -> bool:
    name = path.name.lower()
    return any(fnmatch.fnmatch(name, pattern) for pattern in SECRET_NAME_PATTERNS)


def is_in_skipped_dir(path: Path) -> bool:
    return any(part in SKIP_DIR_NAMES for part in path.parts[:-1])


def is_readable_file(path: Path, max_bytes: int) -> tuple[bool, str]:
    """Return (allowed, reason). Reason explains a refusal in plain words."""
    if is_secret_name(path):
        return False, "it looks like a secrets or credentials file"
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False, f"I can't read {path.suffix or 'extension-less'} files yet"
    try:
        size = path.stat().st_size
    except OSError:
        return False, "the file can't be opened"
    if size > max_bytes:
        return False, f"it is larger than {max_bytes // (1024 * 1024)} MB"
    return True, ""


def read_text(path: Path) -> str:
    """Extract text from a supported file. Returns "" when nothing is readable."""
    suffix = path.suffix.lower()
    try:
        if suffix in PDF_EXTENSIONS:
            return _read_pdf(path)
        if suffix in DOCX_EXTENSIONS:
            return _read_docx(path)
        return _read_plain(path)
    except Exception as exc:  # a broken file must never stop indexing
        logger.warning("Could not read %s: %s", path, exc)
        return ""


def _read_plain(path: Path) -> str:
    data = path.read_bytes()
    if b"\x00" in data[:4096]:
        return ""  # binary file with a text-looking extension
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"[page {number}]\n{text}")
    return "\n\n".join(pages)


def _read_docx(path: Path) -> str:
    try:
        import docx  # python-docx, optional
    except ImportError:
        logger.info("python-docx not installed; skipping %s", path)
        return ""
    document = docx.Document(str(path))
    return "\n".join(p.text for p in document.paragraphs)
