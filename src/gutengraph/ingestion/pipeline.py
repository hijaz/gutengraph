from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

from gutengraph.config import Settings, get_settings
from gutengraph.ingestion.catalog import BookRecord, parse_catalog
from gutengraph.ingestion.checkpoint import Checkpoint
from gutengraph.ingestion.chunker import chunk_book, split_into_sections
from gutengraph.ingestion.cleaner import clean_text
from gutengraph.ingestion.downloader import download_book, download_catalog_file, find_book_file
from gutengraph.ingestion.embedder import embed_batch
from gutengraph.ingestion.extractor import ExtractedEntities, extract_entities

logger = logging.getLogger(__name__)
console = Console()

_BATCH_SIZE = 100  # books per rolling batch


# ─── Runtime stats ────────────────────────────────────────────────────────────

@dataclass
class _Stats:
    total_books: int
    books_done: int = 0
    chunks_done: int = 0
    batch_num: int = 0
    books_in_batch: int = 0
    current: str = ""
    _start: float = field(default_factory=time.monotonic, init=False, repr=False)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._start

    @property
    def books_per_hour(self) -> float:
        e = self.elapsed
        return (self.books_done / e * 3600) if e > 1 else 0.0

    @property
    def chunks_per_hour(self) -> float:
        e = self.elapsed
        return (self.chunks_done / e * 3600) if e > 1 else 0.0

    def _eta(self, remaining_books: float) -> str:
        bph = self.books_per_hour
        if bph <= 0:
            return "—"
        return _fmt(remaining_books / bph * 3600)

    def eta_batch(self, batch_total: int) -> str:
        return self._eta(batch_total - self.books_in_batch)

    def eta_overall(self) -> str:
        return self._eta(self.total_books - self.books_done)


def _fmt(seconds: float) -> str:
    s = int(max(0, seconds))
    d, r = divmod(s, 86400)
    h, r = divmod(r, 3600)
    m, s = divmod(r, 60)
    return f"{d}d {h:02d}h {m:02d}m" if d else f"{h:02d}h {m:02d}m {s:02d}s"


# ─── Live display ─────────────────────────────────────────────────────────────

class _Display:
    """
    Custom rich renderable — rich calls __rich__() on every refresh cycle,
    so the stats panel always shows the current state without explicit live.update() calls.
    """

    def __init__(self, progress: Progress, stats: _Stats, pass_name: str) -> None:
        self.progress = progress
        self.stats = stats
        self.pass_name = pass_name

    def __rich__(self) -> object:
        s = self.stats
        t = Table.grid(padding=(0, 3))
        t.add_column(style="dim", min_width=14)
        t.add_column(min_width=20)
        t.add_column(style="dim", min_width=14)
        t.add_column(min_width=20)

        t.add_row(
            "Books/hr",     f"[bold]{s.books_per_hour:,.0f}[/bold]",
            "Chunks/hr",    f"[bold]{s.chunks_per_hour:,.0f}[/bold]",
        )
        t.add_row(
            "Elapsed",      f"[bold]{_fmt(s.elapsed)}[/bold]",
            "Total chunks", f"[bold]{s.chunks_done:,}[/bold]",
        )
        t.add_row(
            "Batch ETA",    f"[bold cyan]{s.eta_batch(_BATCH_SIZE)}[/bold cyan]",
            "Overall ETA",  f"[bold cyan]{s.eta_overall()}[/bold cyan]",
        )
        if s.current:
            t.add_row("Current", f"[italic]{s.current}[/italic]", "", "")

        return Group(
            self.progress,
            Panel(t, title=f"[bold cyan]{self.pass_name}[/bold cyan]", border_style="cyan"),
        )


# ─── Pass 1 — Embeddings ──────────────────────────────────────────────────────

def run_pass_1(
    records: list[BookRecord],
    settings: Settings,
    data_dir: Path,
    checkpoints_dir: Path,
) -> None:
    """
    Download → clean → chunk → embed → write to local LanceDB.

    Implemented in rolling batches of _BATCH_SIZE books. Each book is checkpointed
    on completion so the run is safely resumable after any interruption.

    After this pass completes, sync to S3:
        aws s3 sync ./data/lancedb s3://<bucket>/vectors
    """
    from gutengraph.vector.store import append_embedded_chunks  # type: ignore[import]

    checkpoint = Checkpoint(checkpoints_dir / "pass1_embeddings.json")
    remaining = [r for r in records if not checkpoint.is_done(r.gutenberg_id)]

    if not remaining:
        console.print("[green]Pass 1 already complete — skipping.[/green]")
        return

    stats = _Stats(total_books=len(records), books_done=checkpoint.completed_count())

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description:<12}"),
        BarColumn(bar_width=32),
        MofNCompleteColumn(),
        TextColumn("[cyan]{task.percentage:>5.1f}%[/cyan]"),
    )
    overall_task = progress.add_task("Overall", total=len(records), completed=stats.books_done)
    batch_task   = progress.add_task("Batch 1", total=_BATCH_SIZE, completed=0)

    with Live(_Display(progress, stats, "Pass 1: Embeddings"), refresh_per_second=4):
        for batch_start in range(0, len(remaining), _BATCH_SIZE):
            batch = remaining[batch_start : batch_start + _BATCH_SIZE]
            stats.batch_num += 1
            stats.books_in_batch = 0
            progress.reset(batch_task, total=len(batch), completed=0)
            progress.update(batch_task, description=f"Batch {stats.batch_num}")

            with httpx.Client(timeout=30) as http:
                for record in batch:
                    stats.current = f"{record.title[:48]}  (ID: {record.gutenberg_id})"
                    try:
                        txt_path = download_book(record, data_dir / "books", http)
                        if txt_path is None:
                            continue

                        raw = txt_path.read_text(encoding="utf-8", errors="replace")
                        chunks = chunk_book(
                            clean_text(raw), record,
                            chunk_size=settings.chunk_size,
                            chunk_overlap=settings.chunk_overlap,
                        )

                        for sub_start in range(0, len(chunks), settings.batch_size):
                            sub = chunks[sub_start : sub_start + settings.batch_size]
                            embedded = embed_batch(sub, http, settings.tei_base_url, settings.embedding_dim)
                            append_embedded_chunks(embedded, settings)
                            stats.chunks_done += len(embedded)

                        checkpoint.mark_done(record.gutenberg_id)
                        stats.books_done += 1
                        progress.advance(overall_task)

                    except Exception as exc:
                        logger.error("Book %d failed: %s", record.gutenberg_id, exc)

                    finally:
                        stats.books_in_batch += 1
                        progress.advance(batch_task)

    console.print("[bold green]Pass 1 complete.[/bold green]")
    console.print(
        f"\n[dim]Sync to S3:[/dim]\n"
        f"  aws s3 sync {data_dir}/lancedb s3://{settings.s3_bucket_name}/vectors\n"
    )


# ─── Pass 2 — Entity extraction ───────────────────────────────────────────────

def run_pass_2(
    records: list[BookRecord],
    settings: Settings,
    data_dir: Path,
    checkpoints_dir: Path,
) -> None:
    """
    Load cleaned text → extract chapter sample → Ollama extraction → KùzuDB.

    Requires Pass 1 to be complete. TEI must be stopped first — both TEI and a
    quantised 7B LLM cannot fit in the same VRAM budget on a consumer GPU.
    """
    from gutengraph.graph.store import upsert_extracted_entities  # type: ignore[import]

    checkpoint = Checkpoint(checkpoints_dir / "pass2_extraction.json")
    remaining = [r for r in records if not checkpoint.is_done(r.gutenberg_id)]

    if not remaining:
        console.print("[green]Pass 2 already complete — skipping.[/green]")
        return

    stats = _Stats(total_books=len(records), books_done=checkpoint.completed_count())

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description:<12}"),
        BarColumn(bar_width=32),
        MofNCompleteColumn(),
        TextColumn("[cyan]{task.percentage:>5.1f}%[/cyan]"),
    )
    overall_task = progress.add_task("Overall", total=len(records), completed=stats.books_done)
    batch_task   = progress.add_task("Batch 1", total=_BATCH_SIZE, completed=0)

    with Live(_Display(progress, stats, "Pass 2: Entity Extraction"), refresh_per_second=4):
        for batch_start in range(0, len(remaining), _BATCH_SIZE):
            batch = remaining[batch_start : batch_start + _BATCH_SIZE]
            stats.batch_num += 1
            stats.books_in_batch = 0
            progress.reset(batch_task, total=len(batch), completed=0)
            progress.update(batch_task, description=f"Batch {stats.batch_num}")

            with httpx.Client(timeout=180) as http:
                for record in batch:
                    stats.current = f"{record.title[:48]}  (ID: {record.gutenberg_id})"
                    try:
                        txt_path = find_book_file(record.gutenberg_id, data_dir / "books")
                        if txt_path is None:
                            logger.warning("Book %d not on disk — skipping", record.gutenberg_id)
                            continue

                        raw = txt_path.read_text(encoding="utf-8", errors="replace")
                        sections = split_into_sections(
                            clean_text(raw), settings.extraction_section_tokens
                        )
                        for section in sections:
                            entities = extract_entities(
                                section, record, http,
                                settings.extraction_ollama_url,
                                settings.extraction_llm_model,
                            )
                            upsert_extracted_entities(entities, record)
                        checkpoint.mark_done(record.gutenberg_id)
                        stats.books_done += 1
                        progress.advance(overall_task)

                    except Exception as exc:
                        logger.error("Book %d extraction failed: %s", record.gutenberg_id, exc)

                    finally:
                        stats.books_in_batch += 1
                        progress.advance(batch_task)

    console.print("[bold green]Pass 2 complete.[/bold green]")


# ─── Entry point ──────────────────────────────────────────────────────────────

def run_pipeline(
    data_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
    only_pass: int = 0,
) -> None:
    """
    Orchestrate the full GütenGraph ingestion pipeline.

    Args:
        data_dir: root for book text files and local LanceDB shards.
                  Defaults to settings.data_dir — set DATA_DIR in .env.
        checkpoints_dir: directory for per-pass progress files.
        only_pass: 0 = both passes, 1 = embeddings only, 2 = extraction only
    """
    settings = get_settings()
    data_dir = data_dir or Path(settings.data_dir)
    checkpoints_dir = checkpoints_dir or Path(settings.checkpoints_dir)

    console.print(f"[dim]Data:        {data_dir}[/dim]")
    console.print(f"[dim]Checkpoints: {checkpoints_dir}[/dim]")

    import shutil
    free_gb = shutil.disk_usage(data_dir.anchor).free / 1e9
    if free_gb < 80:
        console.print(
            f"[yellow]Warning: {free_gb:.0f} GB free on {data_dir.anchor} — "
            f"ingestion needs ~75 GB. Set DATA_DIR to a larger drive.[/yellow]"
        )

    catalog_path = data_dir / "catalog.tar.bz2"
    download_catalog_file(catalog_path)
    records = parse_catalog(catalog_path)

    if settings.dry_run:
        records = records[: settings.dry_run_limit]
        console.print(f"[yellow]DRY RUN — {len(records)} books[/yellow]")

    console.print(f"[bold]Corpus: {len(records):,} books[/bold]")

    # Bibliographic pre-pass — write Author/Subject/Book graph from catalog metadata.
    # This is fast (no LLM, no embedding) and must run before Pass 2 so Book nodes
    # exist when upsert_extracted_entities tries to create APPEARS_IN edges.
    from gutengraph.graph.store import get_connection, upsert_book_record  # type: ignore[import]
    console.print("Pre-populating bibliographic graph layer from catalog…")
    conn = get_connection()
    for record in records:
        upsert_book_record(record, conn)
    console.print(f"[green]Bibliographic layer done — {len(records):,} books written to KùzuDB[/green]\n")

    if only_pass in (0, 1):
        run_pass_1(records, settings, data_dir, checkpoints_dir)

    if only_pass in (0, 2):
        console.print(
            "\n[yellow]Before Pass 2: stop TEI, start Ollama, confirm VRAM is free.[/yellow]"
        )
        run_pass_2(records, settings, data_dir, checkpoints_dir)


