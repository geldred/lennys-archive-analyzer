#!/usr/bin/env python3
"""Pass 2: Synthesize per-episode analyses into aggregated themes,
frameworks, growth patterns, and product strategy insights."""

import json
import logging
import os
import re
import sys
import time
from datetime import datetime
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

MODEL = "claude-opus-4-5-20251101"
EPISODES_DIR = Path(__file__).parent / "output" / "episodes"
OUTPUT_DIR = Path(__file__).parent / "output"
MAX_RETRIES = 3
RETRY_BASE_DELAY = 10

# Opus has a 200K context window. We'll batch if the payload exceeds this
# conservative threshold (in characters — roughly 4 chars per token).
BATCH_CHAR_THRESHOLD = 500_000  # ~125K tokens, leaving room for system + output


SYSTEM_PROMPT = """\
You are a senior product strategy researcher and knowledge synthesizer. You \
have been given per-episode analyses from {episode_count} episodes of \
"Lenny's Podcast" by Lenny Rachitsky, featuring interviews with top product \
leaders, founders, designers, growth experts, and engineering leaders.

Your audience is product leaders, PMs, designers, and founders who want a \
comprehensive reference of the most important patterns, frameworks, and \
insights across the full corpus of episodes.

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
- For contrarian_wisdom, only include genuinely non-obvious positions that challenge conventional PM/startup thinking.
- For most_recommended_resources, rank by frequency of mention across episodes.
- Include 20-30 key_quotes that a product leader would find most compelling and actionable.
- Don't just list — synthesize. Look for patterns ACROSS episodes, not just within them.
- Return ONLY valid JSON. No markdown, no commentary outside the JSON."""


def load_episode_analyses(episodes_dir: Path) -> list[dict]:
    """Load all per-episode JSON files."""
    analyses = []
    for path in sorted(episodes_dir.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # Strip _meta to save tokens in the synthesis payload
        data.pop("_meta", None)
        analyses.append(data)
    return analyses


def compact_for_payload(analyses: list[dict]) -> str:
    """Serialize analyses compactly for the API payload."""
    return json.dumps(analyses, separators=(",", ":"), ensure_ascii=False)


def call_opus(
    client: anthropic.Anthropic, system: str, user_content: str
) -> dict | None:
    """Call Opus with retries and return parsed JSON (uses streaming)."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw_parts = []
            input_tokens = 0
            output_tokens = 0
            with client.messages.stream(
                model=MODEL,
                max_tokens=32768,
                system=system,
                messages=[{"role": "user", "content": user_content}],
            ) as stream:
                for text in stream.text_stream:
                    raw_parts.append(text)
                response = stream.get_final_message()
                input_tokens = response.usage.input_tokens
                output_tokens = response.usage.output_tokens

            raw = "".join(raw_parts).strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```$", "", raw)

            result = json.loads(raw)
            logger.info(
                "  Tokens: %d input / %d output",
                input_tokens,
                output_tokens,
            )
            return result

        except json.JSONDecodeError as e:
            logger.warning(
                "  Attempt %d/%d: Invalid JSON: %s", attempt, MAX_RETRIES, e
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY * attempt)
        except anthropic.RateLimitError:
            delay = RETRY_BASE_DELAY * (2**attempt)
            logger.warning("  Rate limited. Waiting %ds...", delay)
            time.sleep(delay)
        except anthropic.APIError as e:
            logger.error("  Attempt %d/%d: API error: %s", attempt, MAX_RETRIES, e)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY * attempt)

    return None


def synthesize_batch(
    client: anthropic.Anthropic, analyses: list[dict], batch_label: str
) -> dict | None:
    """Run synthesis on a batch of episode analyses."""
    payload = compact_for_payload(analyses)
    date = datetime.now().strftime("%Y-%m-%d")
    system = SYSTEM_PROMPT.format(episode_count=len(analyses), date=date)

    user_content = f"""Here are the per-episode analyses for {len(analyses)} episodes:

{payload}

Synthesize these into the thematic report JSON as specified."""

    logger.info("  Payload size: %d characters (~%d tokens)", len(payload), len(payload) // 4)
    return call_opus(client, system, user_content)


def merge_syntheses(
    client: anthropic.Anthropic, batch_results: list[dict], total_episodes: int
) -> dict | None:
    """Merge multiple batch syntheses into a final report."""
    logger.info("Merging %d batch syntheses into final report...", len(batch_results))

    payload = compact_for_payload(batch_results)
    date = datetime.now().strftime("%Y-%m-%d")

    system = f"""\
You are a senior product strategy researcher. You have been given {len(batch_results)} \
partial synthesis reports, each covering a batch of Lenny's Podcast episodes. \
The total corpus is {total_episodes} episodes.

Merge these partial reports into ONE final comprehensive report using the \
same JSON schema as the inputs. Deduplicate themes, aggregate prevalence \
counts, pick the best quotes, and produce a unified view.

Return ONLY valid JSON matching the schema of the input reports, with \
meta.episodes_analyzed set to {total_episodes} and \
meta.analysis_date set to "{date}"."""

    user_content = f"""Here are the partial synthesis reports to merge:

{payload}

Merge into a single unified report."""

    return call_opus(client, system, user_content)


def json_to_markdown(data: dict) -> str:
    """Convert the synthesis JSON to a readable markdown report."""
    lines = []
    meta = data.get("meta", {})
    lines.append("# Lenny's Podcast Analysis — Thematic Synthesis")
    lines.append("")
    lines.append(f"**Episodes analyzed:** {meta.get('episodes_analyzed', 'N/A')}")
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
        subs = item.get("sub_patterns", [])
        if subs:
            lines.append("**Sub-patterns:**")
            for s in subs:
                lines.append(f"- {s}")
            lines.append("")
        quotes = item.get("representative_quotes", [])
        if quotes:
            for q in quotes:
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
        eps = item.get("example_episodes", [])
        if eps:
            lines.append(f"*Example episodes: {', '.join(eps)}*")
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
        metrics = item.get("key_metrics", [])
        if metrics:
            lines.append("**Key metrics:**")
            for m in metrics:
                lines.append(f"- {m}")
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
        subs = item.get("sub_patterns", [])
        if subs:
            lines.append("**Sub-patterns:**")
            for s in subs:
                lines.append(f"- {s}")
            lines.append("")
        quotes = item.get("representative_quotes", [])
        if quotes:
            for q in quotes:
                lines.append(f"> {q}")
                lines.append("")

    # Company Stage Playbooks
    lines.append("## Company Stage Playbooks")
    lines.append("")
    for item in data.get("company_stage_playbooks", []):
        lines.append(f"### {item.get('stage', 'Unnamed')}")
        lines.append("")
        priorities = item.get("key_priorities", [])
        if priorities:
            lines.append("**Key priorities:**")
            for p in priorities:
                lines.append(f"- {p}")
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
        eps = item.get("supporting_episodes", [])
        if eps:
            lines.append(f"*Supporting episodes: {', '.join(eps)}*")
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
        examples = item.get("example_applications", [])
        if examples:
            lines.append("**Example applications:**")
            for e in examples:
                lines.append(f"- {e}")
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
        steps = item.get("actionable_steps", [])
        if steps:
            lines.append("**Actionable steps:**")
            for s in steps:
                lines.append(f"- {s}")
            lines.append("")
        quotes = item.get("representative_quotes", [])
        if quotes:
            for q in quotes:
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


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    analyses = load_episode_analyses(EPISODES_DIR)
    if not analyses:
        logger.error("No episode analyses found in %s. Run analyze_episodes.py first.", EPISODES_DIR)
        return 1

    logger.info("Loaded %d episode analyses.", len(analyses))

    client = anthropic.Anthropic()
    payload_size = len(compact_for_payload(analyses))
    logger.info("Total payload size: %d characters (~%d tokens)", payload_size, payload_size // 4)

    if payload_size <= BATCH_CHAR_THRESHOLD:
        # Single-shot synthesis
        logger.info("Payload fits in one request. Running single-shot synthesis...")
        result = synthesize_batch(client, analyses, "all")
    else:
        # Batch synthesis + merge
        batch_size = len(analyses) // ((payload_size // BATCH_CHAR_THRESHOLD) + 1)
        batches = [
            analyses[i : i + batch_size]
            for i in range(0, len(analyses), batch_size)
        ]
        logger.info(
            "Payload too large for one request. Splitting into %d batches of ~%d episodes.",
            len(batches),
            batch_size,
        )

        batch_results = []
        for i, batch in enumerate(batches, 1):
            logger.info("Processing batch %d/%d (%d episodes)...", i, len(batches), len(batch))
            batch_result = synthesize_batch(client, batch, f"batch_{i}")
            if batch_result is None:
                logger.error("Batch %d failed. Aborting.", i)
                return 1
            batch_results.append(batch_result)

        result = merge_syntheses(client, batch_results, len(analyses))

    if result is None:
        logger.error("Synthesis failed.")
        return 1

    # Write JSON output
    json_path = OUTPUT_DIR / "synthesis.json"
    json_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved JSON: %s", json_path)

    # Write Markdown report
    md_path = OUTPUT_DIR / "synthesis.md"
    md_path.write_text(json_to_markdown(result), encoding="utf-8")
    logger.info("Saved report: %s", md_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
