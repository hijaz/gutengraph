from __future__ import annotations

import re


# Gutenberg books start with a standard header and end with a standard footer.
# Everything outside these markers is boilerplate, not book content.
_HEADER_PATTERN = re.compile(
    r"\*{3}\s*START OF (?:THE |THIS )?PROJECT GUTENBERG EBOOK.+?\*{3}",
    re.IGNORECASE | re.DOTALL,
)
_FOOTER_PATTERN = re.compile(
    r"\*{3}\s*END OF (?:THE |THIS )?PROJECT GUTENBERG EBOOK.+",
    re.IGNORECASE | re.DOTALL,
)

# OCR and encoding artifacts common in 19th-century scans
_SUBSTITUTIONS: list[tuple[re.Pattern[str], str]] = [
    # Ligatures
    (re.compile(r"æ"), "ae"),
    (re.compile(r"œ"), "oe"),
    (re.compile(r"Æ"), "Ae"),
    (re.compile(r"Œ"), "Oe"),
    # Long dash variants → standard em dash
    (re.compile(r"--+"), "—"),
    # Page headers/footers: lines that are ALL CAPS and short (< 60 chars)
    # typically OCR'd page headers. Remove them.
    (re.compile(r"^[A-Z ,\.\-\'\d]{8,60}$", re.MULTILINE), ""),
    # Repeated underscores/dashes used as section dividers
    (re.compile(r"[_\-]{4,}"), ""),
    # Carriage returns
    (re.compile(r"\r\n"), "\n"),
    (re.compile(r"\r"), "\n"),
    # More than 2 consecutive blank lines → 2 blank lines (paragraph break)
    (re.compile(r"\n{3,}"), "\n\n"),
    # Trailing whitespace on lines
    (re.compile(r"[ \t]+$", re.MULTILINE), ""),
]


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove the Gutenberg header and footer from raw book text."""
    header_match = _HEADER_PATTERN.search(text)
    if header_match:
        text = text[header_match.end():]

    footer_match = _FOOTER_PATTERN.search(text)
    if footer_match:
        text = text[:footer_match.start()]

    return text.strip()


def clean_text(raw: str) -> str:
    """
    Clean a raw Gutenberg text file into prose suitable for chunking.

    Steps:
    1. Strip Gutenberg header/footer boilerplate
    2. Apply OCR and encoding fixes
    3. Normalise whitespace

    Args:
        raw: raw file contents as a string

    Returns:
        Cleaned prose text
    """
    text = strip_gutenberg_boilerplate(raw)

    for pattern, replacement in _SUBSTITUTIONS:
        text = pattern.sub(replacement, text)

    return text.strip()