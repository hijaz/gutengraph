from __future__ import annotations

import logging
from dataclasses import dataclass

import tiktoken

from gutengraph.ingestion.catalog import BookRecord

logger = logging.getLogger(__name__)

# Separators tried in order — paragraph break first, then progressively finer
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

_TOKENISER = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    text: str
    gutenberg_id: int
    chunk_index: int
    title: str
    authors: list[str]
    subjects: list[str]
    token_count: int


def _count_tokens(text: str) -> int:
    return len(_TOKENISER.encode(text))


def _split_recursive(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str],
) -> list[str]:
    """
    Recursively split text using the first separator that produces chunks
    within the target size. Falls back to finer separators as needed.

    This mirrors LangChain's RecursiveCharacterTextSplitter logic but
    operates on token counts rather than character counts, which is more
    accurate for embedding model limits.
    """
    if _count_tokens(text) <= chunk_size:
        return [text] if text.strip() else []

    separator = separators[0]
    remaining_separators = separators[1:]

    parts = text.split(separator) if separator else list(text)

    chunks: list[str] = []
    current_parts: list[str] = []
    current_tokens = 0

    for part in parts:
        part_tokens = _count_tokens(part)

        # If a single part exceeds chunk_size, recurse into it with a finer separator
        if part_tokens > chunk_size:
            if current_parts:
                chunks.append(separator.join(current_parts))
                # Keep overlap: retain last N tokens worth of parts
                overlap_parts: list[str] = []
                overlap_tokens = 0
                for p in reversed(current_parts):
                    t = _count_tokens(p)
                    if overlap_tokens + t > chunk_overlap:
                        break
                    overlap_parts.insert(0, p)
                    overlap_tokens += t
                current_parts = overlap_parts
                current_tokens = overlap_tokens

            if remaining_separators:
                sub_chunks = _split_recursive(
                    part, chunk_size, chunk_overlap, remaining_separators
                )
                chunks.extend(sub_chunks[:-1])
                # Carry the last sub-chunk forward to allow overlap with next parts
                if sub_chunks:
                    last = sub_chunks[-1]
                    current_parts = [last]
                    current_tokens = _count_tokens(last)
            else:
                chunks.append(part)
            continue

        if current_tokens + part_tokens > chunk_size and current_parts:
            chunks.append(separator.join(current_parts))
            # Overlap: roll back
            overlap_parts = []
            overlap_tokens = 0
            for p in reversed(current_parts):
                t = _count_tokens(p)
                if overlap_tokens + t > chunk_overlap:
                    break
                overlap_parts.insert(0, p)
                overlap_tokens += t
            current_parts = overlap_parts
            current_tokens = overlap_tokens

        current_parts.append(part)
        current_tokens += part_tokens

    if current_parts:
        chunks.append(separator.join(current_parts))

    return [c for c in chunks if c.strip()]


def chunk_book(
    text: str,
    record: BookRecord,
    chunk_size: int = 300,
    chunk_overlap: int = 30,
) -> list[Chunk]:
    """
    Split a cleaned book text into overlapping token-bounded chunks.

    Each chunk carries the book's metadata so it can be written to
    LanceDB without a separate join step.

    Args:
        text: cleaned book text (output of cleaner.clean_text)
        record: BookRecord containing book metadata
        chunk_size: target size in tokens
        chunk_overlap: overlap in tokens between adjacent chunks

    Returns:
        List of Chunk objects ready for embedding
    """
    raw_chunks = _split_recursive(text, chunk_size, chunk_overlap, _SEPARATORS)

    result: list[Chunk] = []
    for i, chunk_text in enumerate(raw_chunks):
        result.append(Chunk(
            text=chunk_text,
            gutenberg_id=record.gutenberg_id,
            chunk_index=i,
            title=record.title,
            authors=record.authors,
            subjects=record.subjects,
            token_count=_count_tokens(chunk_text),
        ))

    logger.debug(
        "Book %d '%s' → %d chunks", record.gutenberg_id, record.title[:40], len(result)
    )
    return result


def split_into_sections(text: str, section_tokens: int = 3000) -> list[str]:
    """
    Split a full book text into sequential sections for multi-call entity extraction.

    Each section is section_tokens tokens long (last section may be shorter).
    The pipeline calls the LLM once per section and merges results via KùzuDB MERGE —
    the same character appearing in multiple sections is deduplicated automatically.

    Args:
        text: cleaned book text
        section_tokens: max tokens per section

    Returns:
        List of text sections covering the entire book in order
    """
    tokens = _TOKENISER.encode(text)
    sections = []
    for start in range(0, len(tokens), section_tokens):
        section = _TOKENISER.decode(tokens[start : start + section_tokens])
        if section.strip():
            sections.append(section)
    return sections