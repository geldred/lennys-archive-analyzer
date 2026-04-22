#!/usr/bin/env python3
"""Pass 1: Analyze Lenny's Podcast transcripts and newsletter articles using
Claude Sonnet via the Batch API (50% cost savings over synchronous calls).

Usage:
    python analyze_episodes.py                # submit → poll → collect (full pipeline)
    python analyze_episodes.py --status       # check batch status and exit
    python analyze_episodes.py --resume       # resume polling/collection from saved state
    python analyze_episodes.py --podcasts-only
    python analyze_episodes.py --newsletters-only
"""

import argparse
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env", override=True)

import anthropic

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL = "claude-4-sonnet-20250514"
ARCHIVE_DIR = (
    Path(__file__).parent.parent
    / "Lenny's Archives"
    / "lennys-newsletterpodcastdata-all"
)
PODCASTS_DIR = ARCHIVE_DIR / "podcasts"
NEWSLETTERS_DIR = ARCHIVE_DIR / "newsletters"
OUTPUT_DIR = Path(__file__).parent / "output" / "episodes"
STATE_FILE = Path(__file__).parent / "output" / "batch_state.json"
BATCH_SIZE = 100  # requests per batch submission
POLL_INTERVAL = 60  # seconds between status checks

# ---------------------------------------------------------------------------
# Shared JSON output schema (used by both podcast and newsletter prompts)
# ---------------------------------------------------------------------------
OUTPUT_SCHEMA = """\
{
  "episode_title": "string - cleaned-up title from the source",
  "episode_date": "string - publication date in YYYY-MM-DD format if available, otherwise null",
  "content_type": "podcast | newsletter",
  "guest": {
    "name": "guest name (or 'Multiple Guests' / 'Lenny Rachitsky' for solo/newsletter)",
    "role": "their current or most recent role and company",
    "expertise_areas": ["list of their primary domains of expertise"],
    "background": "brief context: career path, notable achievements, why they are an authority"
  },
  "core_topics": [
    "list of 3-7 main topics covered"
  ],
  "frameworks_and_mental_models": [
    {
      "name": "concise name for the framework or mental model",
      "description": "what the framework is and how it works",
      "application": "how it is applied or recommended",
      "evidence": "direct quote that best illustrates this",
      "source_attribution": "who originated or popularized this framework"
    }
  ],
  "product_strategy_insights": [
    {
      "insight": "concise statement of the strategic insight",
      "reasoning": "the logical argument chain: premise → evidence → conclusion. Why does the guest believe this?",
      "context": "the situation or problem this insight addresses",
      "evidence": "direct quote",
      "applicability": "what types of products/companies/stages this applies to"
    }
  ],
  "growth_and_metrics": [
    {
      "topic": "the growth tactic, metric, or experimentation insight",
      "details": "specifics of how it works or was applied",
      "evidence": "direct quote",
      "metrics_mentioned": ["any specific numbers, benchmarks, or KPIs mentioned"]
    }
  ],
  "career_and_leadership": [
    {
      "lesson": "the career or leadership insight",
      "context": "what experience or situation produced this lesson",
      "evidence": "direct quote",
      "level": "one of: IC, manager, director, VP/executive, founder, general"
    }
  ],
  "company_building_patterns": [
    {
      "pattern": "name of the organizational or company-building pattern",
      "description": "how this pattern works in practice",
      "evidence": "direct quote",
      "stage": "one of: pre-PMF, post-PMF, scaling, mature, general"
    }
  ],
  "design_and_craft": [
    {
      "principle": "the design or craft principle discussed",
      "description": "how it is applied",
      "evidence": "direct quote"
    }
  ],
  "contrarian_or_surprising_views": [
    "list of opinions or recommendations that go against conventional wisdom"
  ],
  "actionable_takeaways": [
    "list of specific, concrete actions someone could implement after reading/listening"
  ],
  "recommended_resources": [
    {
      "title": "book, tool, article, or other resource mentioned",
      "context": "why it was recommended and by whom"
    }
  ]
}"""

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------
PODCAST_SYSTEM_PROMPT = f"""\
You are a senior product strategy researcher analyzing podcast transcripts from \
"Lenny's Podcast" by Lenny Rachitsky. These episodes feature interviews with \
top product leaders, founders, designers, growth experts, and engineering \
leaders from companies like Airbnb, Spotify, Stripe, Figma, Notion, Linear, \
Duolingo, and many others.

Your analysis will be used by product leaders who want to extract actionable \
frameworks, mental models, and strategic patterns from the best minds in \
product, growth, design, and company building.

Analyze the transcript and return a JSON object with this exact structure:

{OUTPUT_SCHEMA}

Guidelines:
- Be specific and concrete, not generic. Every insight should be grounded in what was actually said.
- Use direct quotes as evidence wherever possible. Keep quotes under 2 sentences.
- For frameworks_and_mental_models, capture both well-known frameworks (RICE, JTBD, etc.) AND novel frameworks the guest introduces. Name novel ones descriptively.
- For growth_and_metrics, include any specific numbers, benchmarks, or conversion rates mentioned.
- For career_and_leadership, tag the level so readers can filter by their seniority.
- For company_building_patterns, tag the stage so readers can filter by their company's maturity.
- If the episode is a solo episode by Lenny (no guest), set guest.name to "Lenny Rachitsky".
- If the guest discusses multiple companies or roles, capture insights from each context separately.
- For contrarian_or_surprising_views, only include genuinely non-obvious positions, not platitudes.
- For actionable_takeaways, these should be concrete enough that someone could start doing them tomorrow.
- Return ONLY valid JSON. No markdown, no commentary outside the JSON."""

NEWSLETTER_SYSTEM_PROMPT = f"""\
You are a senior product strategy researcher analyzing newsletter articles from \
"Lenny's Newsletter" by Lenny Rachitsky. These articles contain Lenny's own \
synthesized frameworks, survey data, curated advice from experts, and deep \
dives into product management, growth, design, and company building.

Unlike podcast transcripts, newsletters are Lenny's editorial voice — they \
often synthesize input from multiple experts, present original survey data, \
and distill patterns from his extensive network.

Your analysis will be used by product leaders who want to extract actionable \
frameworks, mental models, and strategic patterns.

Analyze the article and return a JSON object with this exact structure:

{OUTPUT_SCHEMA}

Guidelines:
- Set content_type to "newsletter".
- For guest, set name to "Lenny Rachitsky" unless the article prominently features a specific expert (in which case use their name). Set role to "Newsletter author, product advisor, former Airbnb growth PM".
- Be specific and concrete. Every insight should be grounded in what was actually written.
- Use direct quotes as evidence wherever possible.
- For frameworks_and_mental_models, capture both well-known frameworks AND novel frameworks Lenny introduces or synthesizes.
- If the article includes survey data or benchmarks, capture these in growth_and_metrics with the specific numbers.
- If the article curates advice from multiple experts, attribute insights to each expert where possible.
- For contrarian_or_surprising_views, only include genuinely non-obvious positions.
- For actionable_takeaways, these should be concrete enough to start doing tomorrow.
- Return ONLY valid JSON. No markdown, no commentary outside the JSON."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Extract metadata dict and body from markdown with YAML frontmatter."""
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta = {}
    for line in parts[1].strip().split("\n"):
        if ":" in line:
            key, val = line.split(":", 1)
            val = val.strip().strip('"').strip("'")
            meta[key.strip()] = val
    return meta, parts[2].strip()


def clean_podcast(text: str) -> str:
    """Remove sponsor/ad blocks, preamble, social plugs, URLs, and artifacts."""
    lines = text.split("\n")
    cleaned = []
    skip_block = False

    for line in lines:
        stripped = line.strip()

        # Detect start of ad/sponsor block
        if re.search(
            r"(?:this episode is (?:brought to you|sponsored) by|"
            r"a sponsor of this (?:podcast|episode|show))",
            stripped,
            re.IGNORECASE,
        ):
            skip_block = True
            continue

        if skip_block:
            if re.search(r"\[\d{1,2}:\d{2}(?::\d{2})?\]", stripped):
                skip_block = False
            elif re.match(r"^[A-Z][a-z]+(?: [A-Z][a-z]+)*\s*:", stripped):
                skip_block = False
            else:
                continue

        # Remove standalone URL lines
        if re.match(r"^\s*https?://\S+\s*$", line):
            continue

        # Remove social media / show notes lines
        if re.match(
            r"^(?:Follow me on|Subscribe to|Show notes|Links mentioned|"
            r"Thank you for listening|Get the full transcript|"
            r"Find me on Twitter|Check out my|Hit subscribe|"
            r"Leave a review|Rate and review)",
            stripped,
            re.IGNORECASE,
        ):
            continue

        # Remove YouTube artifacts
        if stripped.lower() in ("[music]", "[applause]", "[laughter]"):
            continue

        # Remove HTML artifacts
        if re.match(r"^<span\b.*?>.*?</span>$", stripped):
            continue

        if stripped == ".":
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


def clean_newsletter(text: str) -> str:
    """Strip image references, markdown artifacts, and excessive whitespace."""
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        # Remove image lines
        if re.match(r"^!\[.*?\]\(.*?\)$", stripped):
            continue
        # Remove standalone URLs
        if re.match(r"^\s*https?://\S+\s*$", line):
            continue
        # Remove HTML tags
        if re.match(r"^</?(?:span|div|img|br)\b.*?>$", stripped):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def build_request(filepath: Path, content_type: str) -> dict:
    """Build a single Batch API request dict from an archive markdown file."""
    text = filepath.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(text)

    title = meta.get("title", filepath.stem.replace("-", " ").title())
    guest = meta.get("guest", "")
    date = meta.get("date", "")

    if content_type == "podcast":
        cleaned = clean_podcast(body)
        system = PODCAST_SYSTEM_PROMPT
        user_prompt = f"""Transcript filename: {filepath.name}
Episode title: {title}
Guest: {guest}
Publication date: {date}

--- TRANSCRIPT START ---
{cleaned}
--- TRANSCRIPT END ---

Analyze this transcript and return the JSON object as specified."""
    else:
        cleaned = clean_newsletter(body)
        system = NEWSLETTER_SYSTEM_PROMPT
        user_prompt = f"""Article filename: {filepath.name}
Article title: {title}
Publication date: {date}

--- ARTICLE START ---
{cleaned}
--- ARTICLE END ---

Analyze this article and return the JSON object as specified."""

    # Batch API custom_id has a 64-char limit; truncate the stem if needed
    prefix = f"{content_type}__"
    stem = filepath.stem
    max_stem = 64 - len(prefix)
    if len(stem) > max_stem:
        # Keep a readable prefix + hash suffix for uniqueness
        import hashlib
        hash_suffix = hashlib.md5(stem.encode()).hexdigest()[:8]
        stem = stem[: max_stem - 9] + "_" + hash_suffix
    custom_id = f"{prefix}{stem}"

    return {
        "custom_id": custom_id,
        "params": {
            "model": MODEL,
            "max_tokens": 8192,
            "system": system,
            "messages": [{"role": "user", "content": user_prompt}],
        },
    }


def load_state() -> dict:
    """Load batch state from disk."""
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"batches": [], "submitted_ids": [], "collected_ids": []}


def save_state(state: dict):
    """Persist batch state to disk."""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def gather_files(podcasts_only: bool = False, newsletters_only: bool = False) -> list[tuple[Path, str]]:
    """Scan archive directories and return (filepath, content_type) pairs."""
    files = []
    if not newsletters_only and PODCASTS_DIR.exists():
        for p in sorted(PODCASTS_DIR.glob("*.md")):
            files.append((p, "podcast"))
    if not podcasts_only and NEWSLETTERS_DIR.exists():
        for p in sorted(NEWSLETTERS_DIR.glob("*.md")):
            files.append((p, "newsletter"))
    return files


def submit_batches(client: anthropic.Anthropic, requests: list[dict], state: dict) -> list[dict]:
    """Submit requests in chunks, saving state after each to avoid losing batch IDs on crash."""
    batches = []
    for i in range(0, len(requests), BATCH_SIZE):
        chunk = requests[i : i + BATCH_SIZE]
        logger.info(
            "Submitting batch %d (%d requests)...",
            len(batches) + 1,
            len(chunk),
        )
        batch = client.messages.batches.create(requests=chunk)
        batch_meta = {
            "id": batch.id,
            "request_count": len(chunk),
            "submitted_at": datetime.now(timezone.utc).isoformat(),
            "custom_ids": [r["custom_id"] for r in chunk],
        }
        batches.append(batch_meta)
        # Save state after each successful submission so we never lose batch IDs
        state["batches"].append(batch_meta)
        state["submitted_ids"].extend(r["custom_id"] for r in chunk)
        save_state(state)
        logger.info("  Batch ID: %s (state saved)", batch.id)
    return batches


def poll_batches(client: anthropic.Anthropic, batch_ids: list[str]) -> bool:
    """Poll until all batches have ended. Returns True if all ended."""
    pending = set(batch_ids)
    while pending:
        for bid in list(pending):
            status = client.messages.batches.retrieve(bid)
            logger.info(
                "  Batch %s: %s  (succeeded=%d, errored=%d, expired=%d)",
                bid[:20],
                status.processing_status,
                status.request_counts.succeeded,
                status.request_counts.errored,
                status.request_counts.expired,
            )
            if status.processing_status == "ended":
                pending.discard(bid)
        if pending:
            logger.info("  Waiting %ds before next poll (%d batches remaining)...", POLL_INTERVAL, len(pending))
            time.sleep(POLL_INTERVAL)
    return True


def collect_results(client: anthropic.Anthropic, state: dict) -> tuple[int, int]:
    """Download results from all batches, save per-episode JSONs. Returns (succeeded, failed)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    succeeded = 0
    failed = 0
    collected = set(state.get("collected_ids", []))

    for batch_meta in state["batches"]:
        bid = batch_meta["id"]
        logger.info("Collecting results from batch %s...", bid[:20])

        for result in client.messages.batches.results(bid):
            cid = result.custom_id
            if cid in collected:
                continue

            if result.result.type == "succeeded":
                msg = result.result.message
                raw = msg.content[0].text.strip()

                # Strip markdown code fences if present
                if raw.startswith("```"):
                    raw = re.sub(r"^```(?:json)?\s*", "", raw)
                    raw = re.sub(r"\s*```$", "", raw)

                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    # Fix common LLM JSON issues: trailing commas, missing commas
                    fixed = re.sub(r",\s*([}\]])", r"\1", raw)  # trailing commas
                    fixed = re.sub(r"(\"\s*\n\s*\")", r'",\n"', fixed)  # missing commas between strings
                    try:
                        data = json.loads(fixed)
                        logger.info("  %s: fixed malformed JSON", cid)
                    except json.JSONDecodeError as e:
                        logger.warning("  %s: invalid JSON (unfixable): %s", cid, e)
                        failed += 1
                        continue

                data["_meta"] = {
                    "custom_id": cid,
                    "input_tokens": msg.usage.input_tokens,
                    "output_tokens": msg.usage.output_tokens,
                    "model": MODEL,
                }

                # Derive filename from custom_id: "podcast__ada-chen-rekhi" -> "podcast__ada-chen-rekhi.json"
                out_path = OUTPUT_DIR / f"{cid}.json"
                out_path.write_text(
                    json.dumps(data, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                logger.info(
                    "  %s: saved (%d in / %d out tokens)",
                    cid[:40],
                    msg.usage.input_tokens,
                    msg.usage.output_tokens,
                )
                succeeded += 1
            else:
                logger.warning("  %s: %s", cid, result.result.type)
                failed += 1

            collected.add(cid)

    state["collected_ids"] = list(collected)
    save_state(state)
    return succeeded, failed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analyze Lenny's Podcast/Newsletter archive via Claude Batch API"
    )
    parser.add_argument("--status", action="store_true", help="Check batch status and exit")
    parser.add_argument("--resume", action="store_true", help="Resume from saved batch state")
    parser.add_argument("--podcasts-only", action="store_true")
    parser.add_argument("--newsletters-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N files (for testing)")
    args = parser.parse_args()

    client = anthropic.Anthropic()
    state = load_state()

    # --status: quick check
    if args.status:
        if not state["batches"]:
            logger.info("No batches submitted yet.")
            return 0
        for b in state["batches"]:
            status = client.messages.batches.retrieve(b["id"])
            logger.info(
                "Batch %s: %s  (succeeded=%d, errored=%d, expired=%d, in_progress=%d)",
                b["id"][:20],
                status.processing_status,
                status.request_counts.succeeded,
                status.request_counts.errored,
                status.request_counts.expired,
                status.request_counts.processing,
            )
        return 0

    # --resume: skip submission, go to poll+collect
    if args.resume:
        if not state["batches"]:
            logger.error("No saved batch state to resume from.")
            return 1
        logger.info("Resuming %d batch(es)...", len(state["batches"]))
    else:
        # Gather files and determine what needs processing
        if not ARCHIVE_DIR.exists():
            logger.error("Archive not found at %s", ARCHIVE_DIR)
            return 1

        all_files = gather_files(args.podcasts_only, args.newsletters_only)
        logger.info("Found %d files in archive.", len(all_files))

        # Check which are already processed
        already_done = set(state.get("collected_ids", []))
        if OUTPUT_DIR.exists():
            already_done.update(p.stem for p in OUTPUT_DIR.glob("*.json"))

        to_process = [
            (fp, ct) for fp, ct in all_files
            if f"{ct}__{fp.stem}" not in already_done
        ]
        skipped = len(all_files) - len(to_process)
        logger.info("Already processed: %d. Remaining: %d.", skipped, len(to_process))

        # Apply --limit for testing
        if args.limit > 0:
            to_process = to_process[: args.limit]
            logger.info("--limit %d: will process only %d files.", args.limit, len(to_process))

        if not to_process:
            logger.info("All files already analyzed. Nothing to submit.")
            return 0

        # Build batch requests
        logger.info("Building batch requests...")
        requests = [build_request(fp, ct) for fp, ct in to_process]

        # Submit (state is saved incrementally after each batch)
        new_batches = submit_batches(client, requests, state)
        logger.info("Submitted %d batch(es). State saved to %s", len(new_batches), STATE_FILE)

    # Poll until all batches complete
    batch_ids = [b["id"] for b in state["batches"]]
    logger.info("Polling %d batch(es) for completion...", len(batch_ids))
    poll_batches(client, batch_ids)

    # Collect results
    logger.info("All batches complete. Collecting results...")
    succeeded, failed = collect_results(client, state)

    logger.info("=" * 60)
    logger.info("Done. Succeeded: %d, Failed: %d", succeeded, failed)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
