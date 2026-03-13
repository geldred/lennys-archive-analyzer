#!/usr/bin/env python3
"""Pass 1: Analyze each Lenny's Podcast transcript with Claude Opus to extract
product strategy frameworks, growth insights, and leadership lessons."""

import json
import logging
import os
import re
import sys
import time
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
TRANSCRIPTS_DIR = Path(__file__).parent / "transcripts"
OUTPUT_DIR = Path(__file__).parent / "output" / "episodes"
MAX_RETRIES = 3
RETRY_BASE_DELAY = 5  # seconds

SYSTEM_PROMPT = """\
You are a senior product strategy researcher analyzing podcast transcripts from \
"Lenny's Podcast" by Lenny Rachitsky. These episodes feature interviews with \
top product leaders, founders, designers, growth experts, and engineering \
leaders from companies like Airbnb, Spotify, Stripe, Figma, Notion, Linear, \
Duolingo, and many others.

Your analysis will be used by product leaders who want to extract actionable \
frameworks, mental models, and strategic patterns from the best minds in \
product, growth, design, and company building.

Analyze the transcript and return a JSON object with this exact structure:

{
  "episode_title": "string - cleaned-up title from the transcript or filename",
  "guest": {
    "name": "guest name (or 'Multiple Guests' / 'Solo - Lenny Rachitsky' if applicable)",
    "role": "their current or most recent role and company",
    "expertise_areas": ["list of their primary domains of expertise"],
    "background": "brief context: career path, notable achievements, why they are an authority"
  },
  "core_topics": [
    "list of 3-7 main topics covered in this episode"
  ],
  "frameworks_and_mental_models": [
    {
      "name": "concise name for the framework or mental model (e.g., 'ICE Scoring', 'Jobs-to-be-Done', or a novel framework the guest introduces)",
      "description": "what the framework is and how it works",
      "application": "how the guest applies it or recommends applying it",
      "evidence": "direct quote from transcript that best illustrates this",
      "source_attribution": "who originated or popularized this framework"
    }
  ],
  "product_strategy_insights": [
    {
      "insight": "concise statement of the strategic insight",
      "context": "the situation or problem this insight addresses",
      "evidence": "direct quote from transcript",
      "applicability": "what types of products/companies/stages this applies to"
    }
  ],
  "growth_and_metrics": [
    {
      "topic": "the growth tactic, metric, or experimentation insight",
      "details": "specifics of how it works or was applied",
      "evidence": "direct quote from transcript",
      "metrics_mentioned": ["any specific numbers, benchmarks, or KPIs mentioned"]
    }
  ],
  "career_and_leadership": [
    {
      "lesson": "the career or leadership insight",
      "context": "what experience or situation produced this lesson",
      "evidence": "direct quote from transcript",
      "level": "one of: IC, manager, director, VP/executive, founder, general"
    }
  ],
  "company_building_patterns": [
    {
      "pattern": "name of the organizational or company-building pattern",
      "description": "how this pattern works in practice",
      "evidence": "direct quote from transcript",
      "stage": "one of: pre-PMF, post-PMF, scaling, mature, general"
    }
  ],
  "design_and_craft": [
    {
      "principle": "the design or craft principle discussed",
      "description": "how it is applied",
      "evidence": "direct quote from transcript"
    }
  ],
  "contrarian_or_surprising_views": [
    "list of opinions or recommendations that go against conventional wisdom or were presented as non-obvious"
  ],
  "actionable_takeaways": [
    "list of specific, concrete actions a product leader could implement after listening to this episode"
  ],
  "recommended_resources": [
    {
      "title": "book, tool, article, or other resource mentioned",
      "context": "why it was recommended and by whom"
    }
  ]
}

Guidelines:
- Be specific and concrete, not generic. Every insight should be grounded in what was actually said in the episode.
- Use direct quotes as evidence wherever possible. Keep quotes under 2 sentences.
- For frameworks_and_mental_models, capture both well-known frameworks (RICE, JTBD, etc.) AND novel frameworks the guest introduces. Name novel ones descriptively.
- For growth_and_metrics, include any specific numbers, benchmarks, or conversion rates mentioned.
- For career_and_leadership, tag the level so readers can filter by their seniority.
- For company_building_patterns, tag the stage so readers can filter by their company's maturity.
- If the episode is a solo episode by Lenny (no guest), focus on the frameworks and advice Lenny shares directly.
- If the guest discusses multiple companies or roles, capture insights from each context separately.
- For contrarian_or_surprising_views, only include genuinely non-obvious positions, not platitudes.
- For actionable_takeaways, these should be concrete enough that someone could start doing them tomorrow.
- Return ONLY valid JSON. No markdown, no commentary outside the JSON."""


def strip_ads(text: str) -> str:
    """Remove sponsor/ad blocks, preamble, social plugs, and URLs."""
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

        # End ad block at next timestamp line or speaker return
        if skip_block:
            if re.search(r"\[\d{1,2}:\d{2}(?::\d{2})?\]", stripped):
                skip_block = False
                # Fall through to include this line
            elif re.match(r"^[A-Z][a-z]+(?: [A-Z][a-z]+)*\s*:", stripped):
                skip_block = False
                # Fall through
            else:
                continue

        # Remove standalone URL lines
        if re.match(r"^\s*https?://\S+\s*$", line):
            continue

        # Remove social media / show notes / subscribe lines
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

        # Remove isolated periods
        if stripped == ".":
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


def title_from_filename(filename: str) -> str:
    """Extract a readable title from the transcript filename."""
    name = Path(filename).stem
    name = name.replace("_", " ")
    name = re.sub(r"^Episode (\d+) ", r"Episode \1: ", name)
    return name


def analyze_transcript(client: anthropic.Anthropic, filepath: Path) -> dict | None:
    """Send a single transcript to Claude Opus for analysis."""
    text = filepath.read_text(encoding="utf-8")
    cleaned = strip_ads(text)
    title = title_from_filename(filepath.name)

    user_prompt = f"""Transcript filename: {filepath.name}
Episode title (from filename): {title}

--- TRANSCRIPT START ---
{cleaned}
--- TRANSCRIPT END ---

Analyze this transcript and return the JSON object as specified."""

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=8192,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )
            raw = response.content[0].text

            # Strip markdown code fences if present
            raw = raw.strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```$", "", raw)

            result = json.loads(raw)
            result["_meta"] = {
                "filename": filepath.name,
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "model": MODEL,
            }
            return result

        except json.JSONDecodeError as e:
            logger.warning(
                "  Attempt %d/%d: Invalid JSON response: %s", attempt, MAX_RETRIES, e
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY * attempt)
        except anthropic.RateLimitError:
            delay = RETRY_BASE_DELAY * (2**attempt)
            logger.warning(
                "  Rate limited. Waiting %ds before retry %d/%d...",
                delay,
                attempt,
                MAX_RETRIES,
            )
            time.sleep(delay)
        except anthropic.APIError as e:
            logger.error(
                "  Attempt %d/%d: API error: %s", attempt, MAX_RETRIES, e
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY * attempt)

    return None


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    transcripts = sorted(TRANSCRIPTS_DIR.glob("*.txt"))
    if not transcripts:
        logger.error("No transcript files found in %s", TRANSCRIPTS_DIR)
        return 1

    # Check which episodes are already processed (resumable)
    already_done = {p.stem for p in OUTPUT_DIR.glob("*.json")}
    to_process = [t for t in transcripts if t.stem not in already_done]

    logger.info(
        "Found %d transcripts. Already processed: %d. Remaining: %d.",
        len(transcripts),
        len(already_done),
        len(to_process),
    )

    if not to_process:
        logger.info("All episodes already analyzed. Nothing to do.")
        return 0

    client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env var
    succeeded = 0
    failed = 0
    total_input_tokens = 0
    total_output_tokens = 0

    for i, filepath in enumerate(to_process, start=1):
        logger.info(
            "[%d/%d] Analyzing: %s", i, len(to_process), filepath.name
        )

        result = analyze_transcript(client, filepath)

        if result is None:
            logger.error("  FAILED after %d retries. Skipping.", MAX_RETRIES)
            failed += 1
            continue

        # Write output
        out_path = OUTPUT_DIR / f"{filepath.stem}.json"
        out_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        input_tok = result["_meta"]["input_tokens"]
        output_tok = result["_meta"]["output_tokens"]
        total_input_tokens += input_tok
        total_output_tokens += output_tok

        logger.info(
            "  Saved. Tokens: %d in / %d out", input_tok, output_tok
        )
        succeeded += 1

    logger.info("=" * 60)
    logger.info("Done. Succeeded: %d, Failed: %d", succeeded, failed)
    logger.info(
        "Total tokens: %d input, %d output",
        total_input_tokens,
        total_output_tokens,
    )

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
