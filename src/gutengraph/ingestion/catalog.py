from __future__ import annotations

import logging
import tarfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Gutenberg RDF namespace URIs
_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_DC  = "http://purl.org/dc/terms/"
_PG  = "http://www.gutenberg.org/2009/pgterms/"


@dataclass
class BookRecord:
    gutenberg_id: int
    title: str
    authors: list[str] = field(default_factory=list)
    subjects: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    download_count: int = 0
    text_url: str = ""
    birth_years: list[int] = field(default_factory=list)
    death_years: list[int] = field(default_factory=list)


def _int_text(el: ET.Element | None) -> int:
    try:
        return int(el.text) if el is not None and el.text else 0
    except ValueError:
        return 0


def _parse_book_rdf(rdf_bytes: bytes) -> BookRecord | None:
    """
    Parse one book's RDF/XML bytes into a BookRecord.

    Uses xml.etree instead of rdflib for throughput: the tarball contains
    75K individual files and rdflib's triple-store overhead (~200ms/file)
    would make catalog parsing take hours. xml.etree direct element
    traversal takes ~0.5ms/file — the full catalog parses in ~40 seconds.
    """
    try:
        root = ET.fromstring(rdf_bytes)
    except ET.ParseError:
        return None

    ebook = root.find(f".//{{{_PG}}}ebook")
    if ebook is None:
        return None

    # Gutenberg ID from the RDF about URI: .../ebooks/1234
    uri = ebook.get(f"{{{_RDF}}}about", "")
    try:
        book_id = int(uri.rstrip("/").rsplit("/", 1)[-1])
    except (ValueError, IndexError):
        return None

    # English-only filter
    langs = [
        n.text or ""
        for n in ebook.findall(f".//{{{_DC}}}language//{{{_RDF}}}value")
    ]
    if "en" not in langs:
        return None

    title_el = ebook.find(f"{{{_DC}}}title")
    if title_el is None or not title_el.text:
        return None

    authors: list[str] = []
    birth_yrs: list[int] = []
    death_yrs: list[int] = []
    for agent in ebook.findall(f"{{{_DC}}}creator/{{{_PG}}}agent"):
        name_el = agent.find(f"{{{_PG}}}name")
        if name_el is not None and name_el.text:
            authors.append(name_el.text)
        b = _int_text(agent.find(f"{{{_PG}}}birthdate"))
        d = _int_text(agent.find(f"{{{_PG}}}deathdate"))
        if b:
            birth_yrs.append(b)
        if d:
            death_yrs.append(d)

    subjects = [
        n.text
        for n in ebook.findall(f".//{{{_DC}}}subject//{{{_RDF}}}value")
        if n.text
    ]

    download_count = _int_text(ebook.find(f"{{{_PG}}}downloads"))

    # text_url left empty — downloader._resolve_url constructs the predictable
    # mirror URL from gutenberg_id when text_url is blank.

    return BookRecord(
        gutenberg_id=book_id,
        title=title_el.text,
        authors=authors,
        subjects=subjects,
        languages=langs,
        download_count=download_count,
        birth_years=birth_yrs,
        death_years=death_yrs,
    )


def parse_catalog(catalog_path: Path) -> list[BookRecord]:
    """
    Parse the Gutenberg catalog from rdf-files.tar.bz2.

    Iterates every .rdf entry in the archive, parses English-language books,
    and returns them sorted by download_count descending so DRY_RUN mode
    always processes the canonical books first.

    Args:
        catalog_path: path to the downloaded rdf-files.tar.bz2

    Returns:
        Sorted list of BookRecord instances
    """
    logger.info("Parsing catalog from %s", catalog_path)
    records: list[BookRecord] = []
    parsed = skipped = 0

    with tarfile.open(catalog_path, "r:bz2") as tar:
        for member in tar.getmembers():
            if not member.name.endswith(".rdf"):
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            record = _parse_book_rdf(fh.read())
            if record is not None:
                records.append(record)
                parsed += 1
            else:
                skipped += 1

            if (parsed + skipped) % 5000 == 0:
                logger.info("  … %d parsed, %d skipped (non-English / no title)", parsed, skipped)

    records.sort(key=lambda r: r.download_count, reverse=True)
    logger.info("Catalog ready — %d English books", parsed)
    return records
