#!/usr/bin/env python3
"""Pass 2: Synthesize per-episode analyses into aggregated themes,
frameworks, growth patterns, and product strategy insights.

Uses Claude Opus via the Batch API for 50% cost savings.

Usage:
    python synthesize_themes.py              # full pipeline: submit → poll → collect
    python synthesize_themes.py --status     # check batch status and exit
    python synthesize_themes.py --resume     # resume from saved state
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
MODEL = "claude-4-opus-20250514"
EPISODES_DIR = Path(__file__).parent / "output" / "episodes"
OUTPUT_DIR = Path(__file__).parent / "output"
STATE_FILE = OUTPUT_DIR / "synthesis_batch_state.json"
POLL_INTERVAL = 60

# Conservative threshold for splitting into batches.
# ~125K tokens of episode data, leaving room for system prompt + output.
BATCH_CHAR_THRESHOLD = 500_000  # characters (~125K tokens at 4 chars/token)


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

SYNTHESIS_SYSTEM_PROMPT = """\
You are a senior product strategy researcher and knowledge synthesizer. You \
have been given per-episode analyses from {episode_count} episodes of \
"Lenny's Podcast" and Lenny's Newsletter by Lenny Rachitsky, featuring \
interviews with top product leaders, founders, designers, growth experts, \
and engineering leaders, plus Lenny's own editorial analysis and survey data.

Your audience is product leaders, PMs, designers, and founders who want a \
comprehensive reference of the most important patterns, frameworks, and \
insights across the full corpus.

Synthesize all the per-episode analyses into a comprehensive thematic report. \
Return a JSON object with this exact structure:

{{
  "meta": {{
    "episodes_analyzed": {episode_count},
    "analysis_date": "{date}"
  }},
  "product_strategy_themes": [
    {{
      "theme": "descriptive name for the strategic theme",
      "prevalence": "appeared in approximately N of {episode_count} episodes",
      "description": "what this strategic pattern looks like across multiple guests and companies",
      "sub_patterns": ["specific variations of this theme"],
      "example_episodes": ["episode titles where this was most prominent"],
      "representative_quotes": ["1-2 direct quotes that best illustrate this theme"],
      "applicability": "what types of products/companies/stages benefit most"
    }}
  ],
  "framework_inventory": [
    {{
      "framework": "name of the framework or mental model",
      "frequency": "how often it appeared across episodes",
      "description": "what the framework is and how it works",
      "notable_proponents": ["guests who discussed or advocated this framework"],
      "typical_application": "the most common way guests apply this framework",
      "example_episodes": ["episodes where this was discussed in depth"]
    }}
  ],
  "growth_strategy_patterns": [
    {{
      "pattern": "name of the growth pattern or tactic",
      "prevalence": "how often discussed across episodes",
      "description": "how this growth strategy works in practice",
      "key_metrics": ["specific metrics or benchmarks mentioned across episodes"],
      "company_examples": ["companies cited as examples of this pattern"],
      "stage_relevance": "what company stage this is most relevant for"
    }}
  ],
  "leadership_and_management_insights": [
    {{
      "theme": "leadership or management theme",
      "prevalence": "how often discussed",
      "description": "what this looks like in practice",
      "sub_patterns": ["specific variations"],
      "level_relevance": "IC / manager / director / VP+ / founder / general",
      "representative_quotes": ["1-2 best quotes"]
    }}
  ],
  "company_stage_playbooks": [
    {{
      "stage": "pre-PMF / post-PMF / scaling / mature",
      "key_priorities": ["what to focus on at this stage"],
      "common_mistakes": ["what guests say companies get wrong at this stage"],
      "recommended_approaches": ["what guests recommend doing"],
      "example_companies": ["companies cited as examples"],
      "supporting_episodes": ["episodes"]
    }}
  ],
  "design_philosophy_patterns": [
    {{
      "philosophy": "name of the design principle or philosophy",
      "prevalence": "how often discussed",
      "description": "what this means in practice",
      "proponents": ["guests who advocate this"],
      "example_applications": ["specific product examples mentioned"]
    }}
  ],
  "career_development_themes": [
    {{
      "theme": "career development theme",
      "prevalence": "how often discussed",
      "description": "what this advice looks like in practice",
      "target_audience": "who this advice is most relevant for",
      "representative_quotes": ["1-2 best quotes"],
      "actionable_steps": ["concrete things someone could do"]
    }}
  ],
  "contrarian_wisdom": [
    {{
      "contrarian_view": "the non-obvious or counter-conventional position",
      "who_said_it": "guest name and context",
      "episode": "episode title",
      "reasoning": "why they hold this view"
    }}
  ],
  "most_recommended_resources": [
    {{
      "resource": "book, tool, article, or framework",
      "type": "book / tool / article / framework / podcast / other",
      "times_mentioned": "how many episodes referenced this",
      "recommenders": ["guests who recommended it"],
      "context": "why it was recommended"
    }}
  ],
  "key_quotes": [
    {{
      "quote": "direct quote",
      "speaker": "who said it",
      "episode": "episode title",
      "context": "what it illustrates",
      "theme": "which theme it maps to"
    }}
  ]
}}

Guidelines:
- Rank themes by prevalence (most common first).
- Be specific and concrete. Every theme should be grounded in actual episode evidence.
- For framework_inventory, deduplicate frameworks that appear under different names but are the same concept.
- For company_stage_playbooks, synthesize advice into coherent playbooks, not just lists.
- For contrarian_wisdom, only include genuinely non-obvious positions.
- For most_recommended_resources, rank by frequency of mention across episodes.
- Include 20-30 key_quotes that a product leader would find most compelling and actionable.
- Don't just list — synthesize. Look for patterns ACROSS episodes, not just within them.
- Return ONLY valid JSON. No markdown, no commentary outside the JSON."""


MERGE_SYSTEM_PROMPT = """\
You are a senior product strategy researcher. You have been given {batch_count} \
partial synthesis reports, each covering a batch of Lenny's Podcast and Newsletter \
content. The total corpus is {total_episodes} episodes/articles.

Merge these partial reports into ONE final comprehensive report using the \
same JSON schema as the inputs. Deduplicate themes, aggregate prevalence \
counts, pick the best quotes, and produce a unified view.

Return ONLY valid JSON matching the schema of the input reports, with \
meta.episodes_analyzed set to {total_episodes} and \
meta.analysis_date set to "{date}"."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_episode_analyses() -> list[dict]:
    """Load all per-episode JSON files, stripping _meta to save tokens."""
    analyses = []
    for path in sorted(EPISODES_DIR.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data.pop("_meta", None)
        analyses.append(data)
    return analyses


def compact(data) -> str:
    """Compact JSON for API payloads."""
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False)


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"phase": "not_started", "synthesis_batches": [], "merge_batch": None}


def save_state(state: dict):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def parse_json_response(raw: str) -> dict | None:
    """Parse JSON from an API response, stripping code fences."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Fix common LLM JSON issues
        fixed = re.sub(r",\s*([}\]])", r"\1", raw)  # trailing commas
        fixed = re.sub(r'("\s*\n\s*")', r'",\n"', fixed)  # missing commas
        try:
            return json.loads(fixed)
        except json.JSONDecodeError as e:
            logger.warning("Invalid JSON (unfixable): %s", e)
            return None


def poll_batch(client: anthropic.Anthropic, batch_id: str):
    """Poll a single batch until it ends."""
    while True:
        status = client.messages.batches.retrieve(batch_id)
        logger.info(
            "  Batch %s: %s (succeeded=%d, errored=%d)",
            batch_id[:20],
            status.processing_status,
            status.request_counts.succeeded,
            status.request_counts.errored,
        )
        if status.processing_status == "ended":
            return
        time.sleep(POLL_INTERVAL)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def submit_synthesis(client: anthropic.Anthropic, analyses: list[dict]) -> list[dict]:
    """Split episodes into batches if needed, submit synthesis requests."""
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    payload = compact(analyses)
    payload_size = len(payload)
    logger.info("Total payload: %d chars (~%d tokens)", payload_size, payload_size // 4)

    if payload_size <= BATCH_CHAR_THRESHOLD:
        # Single synthesis request
        batches_data = [analyses]
    else:
        # Split into batches
        num_batches = (payload_size // BATCH_CHAR_THRESHOLD) + 1
        batch_size = len(analyses) // num_batches
        batches_data = [
            analyses[i : i + batch_size]
            for i in range(0, len(analyses), batch_size)
        ]
        logger.info(
            "Splitting into %d synthesis batches of ~%d episodes.",
            len(batches_data),
            batch_size,
        )

    # Build batch API requests
    requests = []
    for i, batch_episodes in enumerate(batches_data):
        system = SYNTHESIS_SYSTEM_PROMPT.format(
            episode_count=len(batch_episodes),
            date=date,
        )
        user_content = (
            f"Here are the per-episode analyses for {len(batch_episodes)} episodes:\n\n"
            f"{compact(batch_episodes)}\n\n"
            f"Synthesize these into the thematic report JSON as specified."
        )
        requests.append({
            "custom_id": f"synthesis_batch_{i}",
            "params": {
                "model": MODEL,
                "max_tokens": 32000,
                "system": system,
                "messages": [{"role": "user", "content": user_content}],
            },
        })

    batch = client.messages.batches.create(requests=requests)
    logger.info("Submitted synthesis batch: %s (%d requests)", batch.id, len(requests))

    return [{"id": batch.id, "request_count": len(requests)}]


def collect_synthesis(client: anthropic.Anthropic, batch_id: str) -> list[dict]:
    """Collect synthesis results from a completed batch."""
    results = []
    for result in client.messages.batches.results(batch_id):
        if result.result.type == "succeeded":
            raw = result.result.message.content[0].text
            data = parse_json_response(raw)
            if data:
                results.append(data)
                logger.info(
                    "  %s: collected (%d in / %d out tokens)",
                    result.custom_id,
                    result.result.message.usage.input_tokens,
                    result.result.message.usage.output_tokens,
                )
            else:
                logger.warning("  %s: invalid JSON response", result.custom_id)
        else:
            logger.warning("  %s: %s", result.custom_id, result.result.type)
    return results


def submit_merge(client: anthropic.Anthropic, partial_results: list[dict], total_episodes: int) -> str:
    """Submit a merge batch to combine partial synthesis results."""
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    system = MERGE_SYSTEM_PROMPT.format(
        batch_count=len(partial_results),
        total_episodes=total_episodes,
        date=date,
    )
    user_content = (
        f"Here are the partial synthesis reports to merge:\n\n"
        f"{compact(partial_results)}\n\n"
        f"Merge into a single unified report."
    )

    batch = client.messages.batches.create(
        requests=[{
            "custom_id": "merge_final",
            "params": {
                "model": MODEL,
                "max_tokens": 32000,
                "system": system,
                "messages": [{"role": "user", "content": user_content}],
            },
        }]
    )
    logger.info("Submitted merge batch: %s", batch.id)
    return batch.id


def collect_merge(client: anthropic.Anthropic, batch_id: str) -> dict | None:
    """Collect the final merged result."""
    for result in client.messages.batches.results(batch_id):
        if result.result.type == "succeeded":
            raw = result.result.message.content[0].text
            data = parse_json_response(raw)
            if data:
                logger.info(
                    "  Merge collected (%d in / %d out tokens)",
                    result.result.message.usage.input_tokens,
                    result.result.message.usage.output_tokens,
                )
                return data
    return None


# ---------------------------------------------------------------------------
# Markdown generation
# ---------------------------------------------------------------------------

def json_to_markdown(data: dict) -> str:
    """Convert the synthesis JSON to a readable markdown report."""
    lines = []
    meta = data.get("meta", {})
    lines.append("# Lenny's Podcast & Newsletter Analysis — Thematic Synthesis")
    lines.append("")
    lines.append(f"**Episodes/articles analyzed:** {meta.get('episodes_analyzed', 'N/A')}")
    lines.append(f"**Date:** {meta.get('analysis_date', 'N/A')}")
    lines.append("")

    # Product Strategy Themes
    lines.append("## Product Strategy Themes")
    lines.append("")
    for item in data.get("product_strategy_themes", []):
        lines.append(f"### {item.get('theme', 'Unnamed')}")
        lines.append(f"**Prevalence:** {item.get('prevalence', 'N/A')} | **Applicability:** {item.get('applicability', 'N/A')}")
        lines.append("")
        lines.append(item.get("description", ""))
        lines.append("")
        for s in item.get("sub_patterns", []):
            lines.append(f"- {s}")
        if item.get("sub_patterns"):
            lines.append("")
        for q in item.get("representative_quotes", []):
            lines.append(f"> {q}")
            lines.append("")
        eps = item.get("example_episodes", [])
        if eps:
            lines.append(f"*Example episodes: {', '.join(eps)}*")
            lines.append("")

    # Framework Inventory
    lines.append("## Framework Inventory")
    lines.append("")
    for item in data.get("framework_inventory", []):
        lines.append(f"### {item.get('framework', 'Unnamed')}")
        lines.append(f"**Frequency:** {item.get('frequency', 'N/A')}")
        lines.append("")
        lines.append(item.get("description", ""))
        lines.append("")
        proponents = item.get("notable_proponents", [])
        if proponents:
            lines.append(f"**Notable proponents:** {', '.join(proponents)}")
            lines.append("")
        lines.append(f"**Typical application:** {item.get('typical_application', 'N/A')}")
        lines.append("")

    # Growth Strategy Patterns
    lines.append("## Growth Strategy Patterns")
    lines.append("")
    for item in data.get("growth_strategy_patterns", []):
        lines.append(f"### {item.get('pattern', 'Unnamed')}")
        lines.append(f"**Prevalence:** {item.get('prevalence', 'N/A')} | **Stage:** {item.get('stage_relevance', 'N/A')}")
        lines.append("")
        lines.append(item.get("description", ""))
        lines.append("")
        for m in item.get("key_metrics", []):
            lines.append(f"- {m}")
        if item.get("key_metrics"):
            lines.append("")
        companies = item.get("company_examples", [])
        if companies:
            lines.append(f"**Company examples:** {', '.join(companies)}")
            lines.append("")

    # Leadership & Management
    lines.append("## Leadership & Management Insights")
    lines.append("")
    for item in data.get("leadership_and_management_insights", []):
        lines.append(f"### {item.get('theme', 'Unnamed')}")
        lines.append(f"**Prevalence:** {item.get('prevalence', 'N/A')} | **Level:** {item.get('level_relevance', 'N/A')}")
        lines.append("")
        lines.append(item.get("description", ""))
        lines.append("")
        for s in item.get("sub_patterns", []):
            lines.append(f"- {s}")
        if item.get("sub_patterns"):
            lines.append("")
        for q in item.get("representative_quotes", []):
            lines.append(f"> {q}")
            lines.append("")

    # Company Stage Playbooks
    lines.append("## Company Stage Playbooks")
    lines.append("")
    for item in data.get("company_stage_playbooks", []):
        lines.append(f"### {item.get('stage', 'Unnamed')}")
        lines.append("")
        for p in item.get("key_priorities", []):
            lines.append(f"- {p}")
        if item.get("key_priorities"):
            lines.append("")
        mistakes = item.get("common_mistakes", [])
        if mistakes:
            lines.append("**Common mistakes:**")
            for m in mistakes:
                lines.append(f"- {m}")
            lines.append("")
        approaches = item.get("recommended_approaches", [])
        if approaches:
            lines.append("**Recommended approaches:**")
            for a in approaches:
                lines.append(f"- {a}")
            lines.append("")
        companies = item.get("example_companies", [])
        if companies:
            lines.append(f"*Example companies: {', '.join(companies)}*")
            lines.append("")

    # Design Philosophy
    lines.append("## Design Philosophy Patterns")
    lines.append("")
    for item in data.get("design_philosophy_patterns", []):
        lines.append(f"### {item.get('philosophy', 'Unnamed')}")
        lines.append(f"**Prevalence:** {item.get('prevalence', 'N/A')}")
        lines.append("")
        lines.append(item.get("description", ""))
        lines.append("")
        proponents = item.get("proponents", [])
        if proponents:
            lines.append(f"**Proponents:** {', '.join(proponents)}")
            lines.append("")

    # Career Development
    lines.append("## Career Development Themes")
    lines.append("")
    for item in data.get("career_development_themes", []):
        lines.append(f"### {item.get('theme', 'Unnamed')}")
        lines.append(f"**Prevalence:** {item.get('prevalence', 'N/A')} | **For:** {item.get('target_audience', 'N/A')}")
        lines.append("")
        lines.append(item.get("description", ""))
        lines.append("")
        for s in item.get("actionable_steps", []):
            lines.append(f"- {s}")
        if item.get("actionable_steps"):
            lines.append("")
        for q in item.get("representative_quotes", []):
            lines.append(f"> {q}")
            lines.append("")

    # Contrarian Wisdom
    lines.append("## Contrarian Wisdom")
    lines.append("")
    for item in data.get("contrarian_wisdom", []):
        lines.append(f"**{item.get('contrarian_view', 'Unnamed')}**")
        lines.append(f"- Who: {item.get('who_said_it', 'N/A')}")
        lines.append(f"- Episode: {item.get('episode', 'N/A')}")
        lines.append(f"- Reasoning: {item.get('reasoning', 'N/A')}")
        lines.append("")

    # Most Recommended Resources
    lines.append("## Most Recommended Resources")
    lines.append("")
    lines.append("| Resource | Type | Times Mentioned | Recommenders |")
    lines.append("|---|---|---|---|")
    for item in data.get("most_recommended_resources", []):
        recommenders = ", ".join(item.get("recommenders", []))
        lines.append(
            f"| {item.get('resource', '')} | {item.get('type', '')} "
            f"| {item.get('times_mentioned', '')} | {recommenders} |"
        )
    lines.append("")

    # Key Quotes
    lines.append("## Key Quotes")
    lines.append("")
    for item in data.get("key_quotes", []):
        lines.append(f"> \"{item.get('quote', '')}\"")
        lines.append(f">")
        lines.append(f"> — *{item.get('speaker', 'Unknown')}* in *{item.get('episode', 'Unknown')}*")
        lines.append(f">")
        lines.append(f"> Context: {item.get('context', '')} | Theme: {item.get('theme', '')}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Synthesize episode analyses into thematic report via Opus Batch API"
    )
    parser.add_argument("--status", action="store_true", help="Check batch status and exit")
    parser.add_argument("--resume", action="store_true", help="Resume from saved state")
    args = parser.parse_args()

    client = anthropic.Anthropic()
    state = load_state()

    # --status
    if args.status:
        for b in state.get("synthesis_batches", []):
            s = client.messages.batches.retrieve(b["id"])
            logger.info("Synthesis batch %s: %s", b["id"][:20], s.processing_status)
        if state.get("merge_batch"):
            s = client.messages.batches.retrieve(state["merge_batch"])
            logger.info("Merge batch %s: %s", state["merge_batch"][:20], s.processing_status)
        return 0

    analyses = load_episode_analyses()
    if not analyses:
        logger.error("No episode analyses found in %s.", EPISODES_DIR)
        return 1

    logger.info("Loaded %d episode analyses.", len(analyses))
    total_episodes = len(analyses)

    # Phase 1: Submit synthesis batches
    if not args.resume and state["phase"] == "not_started":
        state["synthesis_batches"] = submit_synthesis(client, analyses)
        state["phase"] = "synthesis_submitted"
        state["total_episodes"] = total_episodes
        save_state(state)

    # Phase 2: Poll synthesis batches
    if state["phase"] in ("synthesis_submitted", "not_started") or args.resume:
        for b in state["synthesis_batches"]:
            logger.info("Polling synthesis batch %s...", b["id"][:20])
            poll_batch(client, b["id"])

        # Collect synthesis results
        partial_results = []
        for b in state["synthesis_batches"]:
            results = collect_synthesis(client, b["id"])
            partial_results.extend(results)

        if not partial_results:
            logger.error("No synthesis results collected.")
            return 1

        # If single batch, we're done. If multiple, need merge.
        if len(partial_results) == 1:
            final = partial_results[0]
            state["phase"] = "complete"
            save_state(state)
        else:
            # Save partial results for reference
            partials_path = OUTPUT_DIR / "synthesis_partials.json"
            partials_path.write_text(
                json.dumps(partial_results, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info("Saved %d partial results. Submitting merge...", len(partial_results))

            merge_id = submit_merge(client, partial_results, state.get("total_episodes", total_episodes))
            state["merge_batch"] = merge_id
            state["phase"] = "merge_submitted"
            save_state(state)

            # Poll merge
            poll_batch(client, merge_id)
            final = collect_merge(client, merge_id)
            if final is None:
                logger.error("Merge failed.")
                return 1
            state["phase"] = "complete"
            save_state(state)

    elif state["phase"] == "merge_submitted":
        # Resume merge polling
        poll_batch(client, state["merge_batch"])
        final = collect_merge(client, state["merge_batch"])
        if final is None:
            logger.error("Merge failed.")
            return 1
        state["phase"] = "complete"
        save_state(state)
    elif state["phase"] == "complete":
        logger.info("Synthesis already complete. Regenerating outputs...")
        json_path = OUTPUT_DIR / "synthesis.json"
        if json_path.exists():
            final = json.loads(json_path.read_text(encoding="utf-8"))
        else:
            logger.error("No synthesis.json found despite complete state.")
            return 1
    else:
        logger.error("Unknown state phase: %s", state["phase"])
        return 1

    # Write outputs
    json_path = OUTPUT_DIR / "synthesis.json"
    json_path.write_text(
        json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved JSON: %s", json_path)

    md_path = OUTPUT_DIR / "synthesis.md"
    md_path.write_text(json_to_markdown(final), encoding="utf-8")
    logger.info("Saved report: %s", md_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
