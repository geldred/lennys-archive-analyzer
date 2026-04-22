#!/usr/bin/env python3
"""Query the local vector index to find relevant insights from Lenny's archive.

Usage:
    # Single query
    python query_embeddings.py "How should I price my developer tool?"

    # Interactive mode
    python query_embeddings.py

    # Filter by chunk type or guest
    python query_embeddings.py "PLG vs sales-led" --type strategy --top 10
    python query_embeddings.py "hiring" --guest "Shreyas Doshi"

    # Show full raw data for each result
    python query_embeddings.py "metrics for PMF" --verbose

Prerequisites:
    pip install voyageai numpy python-dotenv
    Run build_embeddings.py first to create the index.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env", override=True)

import numpy as np
import voyageai

logging.basicConfig(
    level=logging.WARNING,
    format="%(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EMBEDDINGS_DIR = Path(__file__).parent / "output" / "embeddings"
DEFAULT_MODEL = "voyage-3-large"


# ---------------------------------------------------------------------------
# Index loading
# ---------------------------------------------------------------------------

class VectorIndex:
    """Simple in-memory vector index backed by numpy."""

    def __init__(self, vectors_path: Path, metadata_path: Path):
        self.vectors = np.load(vectors_path)  # (N, D), already normalized
        with open(metadata_path, encoding="utf-8") as f:
            self.metadata = json.load(f)
        assert len(self.vectors) == len(self.metadata), (
            f"Vector/metadata mismatch: {len(self.vectors)} vs {len(self.metadata)}"
        )

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        chunk_type: str | None = None,
        guest: str | None = None,
    ) -> list[dict]:
        """Return top-k most similar chunks, optionally filtered."""
        # Cosine similarity via dot product (vectors are pre-normalized)
        similarities = self.vectors @ query_vector

        # Build candidate mask for filtering
        mask = np.ones(len(self.metadata), dtype=bool)
        if chunk_type:
            mask &= np.array([
                m["chunk_type"] == chunk_type for m in self.metadata
            ])
        if guest:
            guest_lower = guest.lower()
            mask &= np.array([
                guest_lower in m["metadata"].get("guest", "").lower()
                for m in self.metadata
            ])

        # Apply mask
        similarities = np.where(mask, similarities, -1.0)

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score <= -1.0:
                break  # no more valid results
            results.append({
                "rank": len(results) + 1,
                "score": round(score, 4),
                **self.metadata[idx],
            })
        return results


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def format_result(r: dict, verbose: bool = False) -> str:
    """Format a single search result for display."""
    meta = r["metadata"]
    lines = [
        f"  [{r['rank']}] (score: {r['score']:.4f})  {r['chunk_type'].upper()}",
        f"      Guest: {meta.get('guest', '?')}",
        f"      Episode: {meta.get('episode_title', '?')}",
    ]
    if meta.get("episode_date"):
        lines[-1] += f"  ({meta['episode_date']})"

    # Show the embedded text (the natural language rendering)
    lines.append(f"      {r['text']}")

    if verbose and r.get("raw"):
        # Show the evidence quote if available
        raw = r["raw"]
        evidence = raw.get("evidence", "")
        if evidence:
            lines.append(f"      Evidence: \"{evidence}\"")
        # Show any additional structured fields
        for key in ("applicability", "metrics_mentioned", "level", "stage"):
            val = raw.get(key)
            if val:
                lines.append(f"      {key}: {val}")

    return "\n".join(lines)


def run_query(
    index: VectorIndex,
    vo: voyageai.Client,
    query: str,
    model: str,
    top_k: int = 5,
    chunk_type: str | None = None,
    guest: str | None = None,
    verbose: bool = False,
) -> list[dict]:
    """Embed a query and search the index."""
    # Embed the query
    result = vo.embed([query], model=model, input_type="query")
    query_vec = np.array(result.embeddings[0], dtype=np.float32)

    # Normalize
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec /= norm

    # Search
    results = index.search(
        query_vec, top_k=top_k, chunk_type=chunk_type, guest=guest,
    )

    # Display
    print(f"\n  Query: \"{query}\"")
    if chunk_type:
        print(f"  Filter: chunk_type={chunk_type}")
    if guest:
        print(f"  Filter: guest={guest}")
    print(f"  Results: {len(results)}")
    print()

    for r in results:
        print(format_result(r, verbose=verbose))
        print()

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Query the Lenny's Archive vector index"
    )
    parser.add_argument(
        "query", nargs="?", default=None,
        help="Search query (omit for interactive mode)",
    )
    parser.add_argument(
        "--top", type=int, default=5,
        help="Number of results to return (default: 5)",
    )
    parser.add_argument(
        "--type", dest="chunk_type", default=None,
        choices=["framework", "strategy", "growth", "leadership",
                 "company_building", "design", "contrarian", "takeaway"],
        help="Filter by chunk type",
    )
    parser.add_argument(
        "--guest", default=None,
        help="Filter by guest name (partial match, case-insensitive)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show full raw data including evidence quotes",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"Voyage AI model (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--json", dest="output_json", action="store_true",
        help="Output results as JSON instead of formatted text",
    )
    args = parser.parse_args()

    # Load index
    vectors_path = EMBEDDINGS_DIR / "vectors.npy"
    metadata_path = EMBEDDINGS_DIR / "metadata.json"

    if not vectors_path.exists() or not metadata_path.exists():
        print(
            "Error: Vector index not found. Run build_embeddings.py first.",
            file=sys.stderr,
        )
        return 1

    print(f"Loading index ({vectors_path.stat().st_size / 1024 / 1024:.1f} MB)...")
    index = VectorIndex(vectors_path, metadata_path)
    print(f"Loaded {len(index.metadata)} chunks.")

    # Initialize Voyage client
    vo = voyageai.Client()

    # Single query mode
    if args.query:
        results = run_query(
            index, vo, args.query, args.model,
            top_k=args.top, chunk_type=args.chunk_type,
            guest=args.guest, verbose=args.verbose,
        )
        if args.output_json:
            print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0

    # Interactive mode
    print("\nInteractive mode. Type a query and press Enter. Ctrl+C to exit.\n")
    print("  Tips:")
    print("    - Just type naturally: 'how to hire your first PM'")
    print("    - Prefix with @guest to filter: '@shreyas prioritization'")
    print("    - Prefix with #type to filter: '#framework mental models'")
    print()

    try:
        while True:
            try:
                query = input("  > ").strip()
            except EOFError:
                break

            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                break

            # Parse inline filters
            chunk_type = args.chunk_type
            guest = args.guest

            # @guest filter
            if query.startswith("@"):
                parts = query.split(" ", 1)
                guest = parts[0][1:]  # strip @
                query = parts[1] if len(parts) > 1 else guest

            # #type filter
            if query.startswith("#"):
                parts = query.split(" ", 1)
                chunk_type = parts[0][1:]  # strip #
                query = parts[1] if len(parts) > 1 else chunk_type

            run_query(
                index, vo, query, args.model,
                top_k=args.top, chunk_type=chunk_type,
                guest=guest, verbose=args.verbose,
            )
    except KeyboardInterrupt:
        print("\n\nGoodbye!")

    return 0


if __name__ == "__main__":
    sys.exit(main())
