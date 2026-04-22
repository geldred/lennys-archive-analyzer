#!/usr/bin/env python3
"""Build a local vector index from per-episode JSON analyses using Voyage AI
embeddings. Pure numpy storage — no vector DB required.

Outputs:
    output/embeddings/vectors.npy    — numpy array of shape (N, 1024)
    output/embeddings/metadata.json  — list of dicts: one per chunk with source
                                       info, chunk type, and the original text

Usage:
    python build_embeddings.py                  # embed all episodes
    python build_embeddings.py --dry-run        # show chunk counts, skip API calls
    python build_embeddings.py --model voyage-4-large  # use a different model

Prerequisites:
    pip install voyageai numpy python-dotenv
    Set VOYAGE_API_KEY in your .env file.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env", override=True)

import numpy as np
import voyageai

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EPISODES_DIR = Path(__file__).parent / "output" / "episodes"
EMBEDDINGS_DIR = Path(__file__).parent / "output" / "embeddings"
DEFAULT_MODEL = "voyage-3-large"
DIMENSIONS = 1024
BATCH_SIZE = 128  # texts per API call (well under the 1000/120K-token limits)
RETRY_DELAY = 5   # seconds to wait on rate-limit errors


# ---------------------------------------------------------------------------
# Chunking: convert structured JSON into embeddable text chunks
# ---------------------------------------------------------------------------

def _guest_prefix(ep: dict) -> str:
    """Build a 'Guest Name (Role)' prefix for attribution."""
    guest = ep.get("guest", {})
    name = guest.get("name", "Unknown")
    role = guest.get("role", "")
    if role:
        return f"{name} ({role})"
    return name


def chunk_episode(ep: dict) -> list[dict]:
    """Convert one per-episode JSON into a list of embeddable chunks.

    Each chunk is a dict with:
        text       — natural language rendering for embedding
        chunk_type — category label (framework, strategy, growth, etc.)
        metadata   — source info for retrieval display
        raw        — the original structured data
    """
    chunks = []
    prefix = _guest_prefix(ep)
    title = ep.get("episode_title", "Unknown Episode")
    date = ep.get("episode_date") or ""
    content_type = ep.get("content_type", "podcast")

    base_meta = {
        "guest": ep.get("guest", {}).get("name", "Unknown"),
        "episode_title": title,
        "episode_date": date,
        "content_type": content_type,
    }

    # --- Frameworks ---
    for fw in ep.get("frameworks_and_mental_models", []):
        name = fw.get("name", "")
        desc = fw.get("description", "")
        app = fw.get("application", "")
        text = f"{prefix} — Framework: {name}. {desc}"
        if app:
            text += f" Application: {app}"
        chunks.append({
            "text": text.strip(),
            "chunk_type": "framework",
            "metadata": {**base_meta, "framework_name": name},
            "raw": fw,
        })

    # --- Product strategy insights ---
    for ins in ep.get("product_strategy_insights", []):
        insight = ins.get("insight", "")
        context = ins.get("context", "")
        applicability = ins.get("applicability", "")
        reasoning = ins.get("reasoning", "")
        text = f"{prefix} — Strategy: {insight}"
        if context:
            text += f" Context: {context}"
        if applicability:
            text += f" Applies to: {applicability}"
        if reasoning:
            text += f" Reasoning: {reasoning}"
        chunks.append({
            "text": text.strip(),
            "chunk_type": "strategy",
            "metadata": {**base_meta},
            "raw": ins,
        })

    # --- Growth and metrics ---
    for g in ep.get("growth_and_metrics", []):
        topic = g.get("topic", "")
        details = g.get("details", "")
        metrics = g.get("metrics_mentioned", [])
        text = f"{prefix} — Growth: {topic}. {details}"
        if metrics:
            text += f" Metrics: {', '.join(str(m) for m in metrics)}"
        chunks.append({
            "text": text.strip(),
            "chunk_type": "growth",
            "metadata": {**base_meta},
            "raw": g,
        })

    # --- Career and leadership ---
    for cl in ep.get("career_and_leadership", []):
        lesson = cl.get("lesson", "")
        context = cl.get("context", "")
        level = cl.get("level", "general")
        text = f"{prefix} — Leadership ({level}): {lesson}"
        if context:
            text += f" Context: {context}"
        chunks.append({
            "text": text.strip(),
            "chunk_type": "leadership",
            "metadata": {**base_meta, "level": level},
            "raw": cl,
        })

    # --- Company building patterns ---
    for cb in ep.get("company_building_patterns", []):
        pattern = cb.get("pattern", "")
        desc = cb.get("description", "")
        stage = cb.get("stage", "general")
        text = f"{prefix} — Company building ({stage}): {pattern}. {desc}"
        chunks.append({
            "text": text.strip(),
            "chunk_type": "company_building",
            "metadata": {**base_meta, "stage": stage},
            "raw": cb,
        })

    # --- Design and craft ---
    for dc in ep.get("design_and_craft", []):
        principle = dc.get("principle", "")
        desc = dc.get("description", "")
        text = f"{prefix} — Design: {principle}. {desc}"
        chunks.append({
            "text": text.strip(),
            "chunk_type": "design",
            "metadata": {**base_meta},
            "raw": dc,
        })

    # --- Contrarian / surprising views ---
    for cv in ep.get("contrarian_or_surprising_views", []):
        if isinstance(cv, str):
            text = f"{prefix} — Contrarian view: {cv}"
            chunks.append({
                "text": text.strip(),
                "chunk_type": "contrarian",
                "metadata": {**base_meta},
                "raw": {"view": cv},
            })

    # --- Actionable takeaways ---
    for at in ep.get("actionable_takeaways", []):
        if isinstance(at, str):
            text = f"{prefix} — Actionable takeaway: {at}"
            chunks.append({
                "text": text.strip(),
                "chunk_type": "takeaway",
                "metadata": {**base_meta},
                "raw": {"takeaway": at},
            })

    return chunks


# ---------------------------------------------------------------------------
# Embedding with batched API calls
# ---------------------------------------------------------------------------

def embed_chunks(
    vo: voyageai.Client,
    chunks: list[dict],
    model: str,
) -> np.ndarray:
    """Embed all chunks via Voyage AI, returning an (N, D) numpy array."""
    texts = [c["text"] for c in chunks]
    all_embeddings = []
    total_tokens = 0

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        batch_num = (i // BATCH_SIZE) + 1
        total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE

        # Retry loop for rate limits
        for attempt in range(5):
            try:
                result = vo.embed(batch, model=model, input_type="document")
                break
            except Exception as e:
                if "rate" in str(e).lower() and attempt < 4:
                    wait = RETRY_DELAY * (2 ** attempt)
                    logger.warning("Rate limited, waiting %ds... (%s)", wait, e)
                    time.sleep(wait)
                else:
                    raise

        all_embeddings.extend(result.embeddings)
        total_tokens += result.total_tokens
        logger.info(
            "  Batch %d/%d: embedded %d chunks (%d tokens cumulative)",
            batch_num, total_batches, len(batch), total_tokens,
        )

    logger.info("Total tokens used: %d", total_tokens)
    return np.array(all_embeddings, dtype=np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Build vector index from per-episode JSON analyses"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Count chunks and estimate tokens without calling the API",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"Voyage AI model to use (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    # Load episodes
    episode_files = sorted(EPISODES_DIR.glob("*.json"))
    if not episode_files:
        logger.error("No episode JSONs found in %s. Run analyze_episodes.py first.", EPISODES_DIR)
        return 1

    logger.info("Loading %d episode analyses...", len(episode_files))
    all_chunks = []
    for path in episode_files:
        with open(path, encoding="utf-8") as f:
            ep = json.load(f)
        chunks = chunk_episode(ep)
        all_chunks.extend(chunks)

    logger.info("Generated %d chunks from %d episodes.", len(all_chunks), len(episode_files))

    # Stats by chunk type
    type_counts = {}
    for c in all_chunks:
        ct = c["chunk_type"]
        type_counts[ct] = type_counts.get(ct, 0) + 1
    for ct, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        logger.info("  %-20s %d chunks", ct, count)

    # Rough token estimate (~1 token per 4 chars)
    total_chars = sum(len(c["text"]) for c in all_chunks)
    est_tokens = total_chars // 4
    logger.info("Estimated tokens: ~%d (~$%.3f at Voyage pricing)", est_tokens, est_tokens / 1_000_000 * 0.06)

    if args.dry_run:
        logger.info("Dry run complete. No API calls made.")
        return 0

    # Embed
    vo = voyageai.Client()
    logger.info("Embedding %d chunks with %s...", len(all_chunks), args.model)
    vectors = embed_chunks(vo, all_chunks, args.model)
    logger.info("Vectors shape: %s", vectors.shape)

    # Normalize vectors for cosine similarity (so dot product = cosine sim)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1  # avoid division by zero
    vectors = vectors / norms

    # Save
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    vectors_path = EMBEDDINGS_DIR / "vectors.npy"
    np.save(vectors_path, vectors)
    logger.info("Saved vectors to %s", vectors_path)

    # Save metadata (everything except the numpy vectors)
    metadata = []
    for c in all_chunks:
        metadata.append({
            "text": c["text"],
            "chunk_type": c["chunk_type"],
            "metadata": c["metadata"],
            "raw": c["raw"],
        })

    meta_path = EMBEDDINGS_DIR / "metadata.json"
    meta_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved metadata to %s", meta_path)

    # Summary
    logger.info("=" * 60)
    logger.info("Done. %d chunks embedded and indexed.", len(all_chunks))
    logger.info("  Vectors: %s (%s)", vectors_path, f"{vectors_path.stat().st_size / 1024 / 1024:.1f} MB")
    logger.info("  Metadata: %s (%s)", meta_path, f"{meta_path.stat().st_size / 1024 / 1024:.1f} MB")
    logger.info("")
    logger.info("Next: python query_embeddings.py \"How should I price my developer tool?\"")

    return 0


if __name__ == "__main__":
    sys.exit(main())
