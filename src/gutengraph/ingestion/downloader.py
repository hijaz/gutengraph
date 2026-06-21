from __future__ import annotations

import logging
import time
from pathlib import Path

import httpx

from gutengraph.ingestion.catalog import BookRecord

logger = logging.getLogger(__name__)

# Gutenberg asks scrapers to use their mirror list and not hammer
# the main server. We respect a minimum delay between requests.
_REQUEST_DELAY_SECONDS = 2.0
_MAX_RETRIES = 3
_GUTENBERG_MIRROR = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"


def _resolve_url(record: BookRecord) -> str:
    """Use the catalog URL if present, otherwise fall back to the
    predictable mirror pattern."""
    if record.text_url:
        return record.text_url
    return _GUTENBERG_MIRROR.format(id=record.gutenberg_id)


def find_book_file(book_id: int, output_dir: Path) -> Path | None:
    """Check both naming conventions: pipeline-saved {id}.txt and rsync pg{id}.txt."""
    for name in (f"{book_id}.txt", f"pg{book_id}.txt"):
        p = output_dir / name
        if p.exists():
            return p
    return None


def download_book(
    record: BookRecord,
    output_dir: Path,
    client: httpx.Client,
) -> Path | None:
    """
    Download a single book's plain text file.

    Returns the local path on success, None if the book couldn't be fetched
    after all retries (some catalog entries have no usable text file).

    Args:
        record: BookRecord from the catalog parser
        output_dir: directory to write the .txt file into
        client: shared httpx.Client (connection pool reuse)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / f"{record.gutenberg_id}.txt"

    existing = find_book_file(record.gutenberg_id, output_dir)
    if existing:
        logger.debug("Already on disk: %s", existing)
        return existing

    url = _resolve_url(record)
    if not url:
        logger.warning("No URL for book %d — skipping", record.gutenberg_id)
        return None

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            time.sleep(_REQUEST_DELAY_SECONDS)
            response = client.get(url, follow_redirects=True, timeout=30)
            response.raise_for_status()
            dest.write_bytes(response.content)
            logger.debug("Downloaded book %d → %s", record.gutenberg_id, dest)
            return dest
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                logger.warning("404 for book %d — no text file available", record.gutenberg_id)
                return None
            logger.warning(
                "HTTP %d for book %d (attempt %d/%d)",
                e.response.status_code, record.gutenberg_id, attempt, _MAX_RETRIES
            )
        except httpx.RequestError as e:
            logger.warning(
                "Network error for book %d (attempt %d/%d): %s",
                record.gutenberg_id, attempt, _MAX_RETRIES, e
            )

    logger.error("Failed to download book %d after %d attempts", record.gutenberg_id, _MAX_RETRIES)
    return None


def download_catalog_file(dest: Path) -> Path:
    """
    Download the Gutenberg RDF catalog if not already present.

    The catalog is ~100MB compressed. We download it once and reuse it.

    Args:
        dest: local path to save catalog.rdf.gz

    Returns:
        Path to the downloaded file
    """
    catalog_url = "https://www.gutenberg.org/cache/epub/feeds/rdf-files.tar.bz2"

    if dest.exists():
        logger.info("Catalog already present at %s", dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Gutenberg catalog from %s", catalog_url)

    with httpx.Client() as client:
        with client.stream("GET", catalog_url, follow_redirects=True, timeout=300) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(chunk_size=65536):
                    f.write(chunk)

    logger.info("Catalog downloaded → %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest