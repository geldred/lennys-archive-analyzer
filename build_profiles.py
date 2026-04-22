#!/usr/bin/env python3
"""Pass 1.5: Build guest profiles and topic-to-guest index from per-episode
analyses. Pure aggregation — no LLM calls required.

Outputs:
    output/guest_profiles.json   — per-guest stance profiles with all their
                                   frameworks, insights, and positions
    output/topic_index.json      — inverted index: topic → relevant guests
    output/disagreements.json    — pairs of guests who hold opposing views

Usage:
    python build_profiles.py
"""

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

EPISODES_DIR = Path(__file__).parent / "output" / "episodes"
OUTPUT_DIR = Path(__file__).parent / "output"


def load_episodes() -> list[dict]:
    """Load all per-episode JSON files."""
    episodes = []
    for path in sorted(EPISODES_DIR.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            episodes.append(json.load(f))
    return episodes


def normalize_name(name: str) -> str:
    """Normalize guest names for grouping (handle minor variations)."""
    return name.strip().title()


def build_guest_profiles(episodes: list[dict]) -> dict:
    """Group episodes by guest and aggregate their positions."""
    profiles = defaultdict(lambda: {
        "name": "",
        "roles": [],
        "expertise_areas": set(),
        "episodes": [],
        "frameworks": [],
        "key_positions": [],
        "growth_insights": [],
        "leadership_insights": [],
        "company_building": [],
        "contrarian_views": [],
        "recommended_resources": [],
    })

    for ep in episodes:
        guest = ep.get("guest", {})
        name = normalize_name(guest.get("name", "Unknown"))
        title = ep.get("episode_title", "Unknown Episode")
        content_type = ep.get("content_type", "podcast")
        ep_date = ep.get("episode_date") or ""

        p = profiles[name]
        p["name"] = name

        # Roles
        role = guest.get("role", "")
        if role and role not in p["roles"]:
            p["roles"].append(role)

        # Expertise
        for area in guest.get("expertise_areas", []):
            p["expertise_areas"].add(area.lower())

        # Episode reference
        p["episodes"].append({
            "title": title,
            "date": ep_date,
            "content_type": content_type,
            "core_topics": ep.get("core_topics", []),
        })

        # Frameworks
        for fw in ep.get("frameworks_and_mental_models", []):
            p["frameworks"].append({
                "name": fw.get("name", ""),
                "description": fw.get("description", ""),
                "application": fw.get("application", ""),
                "evidence": fw.get("evidence", ""),
                "episode": title,
                "date": ep_date,
            })

        # Product strategy positions
        for ins in ep.get("product_strategy_insights", []):
            p["key_positions"].append({
                "insight": ins.get("insight", ""),
                "reasoning": ins.get("reasoning", ""),
                "context": ins.get("context", ""),
                "applicability": ins.get("applicability", ""),
                "evidence": ins.get("evidence", ""),
                "episode": title,
                "date": ep_date,
            })

        # Growth insights
        for g in ep.get("growth_and_metrics", []):
            p["growth_insights"].append({
                "topic": g.get("topic", ""),
                "details": g.get("details", ""),
                "metrics": g.get("metrics_mentioned", []),
                "episode": title,
                "date": ep_date,
            })

        # Leadership
        for l in ep.get("career_and_leadership", []):
            p["leadership_insights"].append({
                "lesson": l.get("lesson", ""),
                "context": l.get("context", ""),
                "level": l.get("level", "general"),
                "episode": title,
                "date": ep_date,
            })

        # Company building
        for cb in ep.get("company_building_patterns", []):
            p["company_building"].append({
                "pattern": cb.get("pattern", ""),
                "description": cb.get("description", ""),
                "stage": cb.get("stage", "general"),
                "episode": title,
                "date": ep_date,
            })

        # Contrarian views
        for cv in ep.get("contrarian_or_surprising_views", []):
            p["contrarian_views"].append({
                "view": cv,
                "episode": title,
                "date": ep_date,
            })

        # Resources
        for r in ep.get("recommended_resources", []):
            p["recommended_resources"].append({
                "title": r.get("title", ""),
                "context": r.get("context", ""),
                "episode": title,
            })

    # Convert sets to sorted lists, sort episodes by date, add recency metadata
    result = {}
    for name, p in profiles.items():
        p["expertise_areas"] = sorted(p["expertise_areas"])
        p["episode_count"] = len(p["episodes"])
        # Sort episodes chronologically
        p["episodes"].sort(key=lambda e: e.get("date") or "")
        # Surface the most recent episode date for quick filtering
        dated_eps = [e for e in p["episodes"] if e.get("date")]
        p["most_recent_date"] = dated_eps[-1]["date"] if dated_eps else None
        result[name] = p

    return dict(sorted(result.items()))


def build_topic_index(episodes: list[dict]) -> dict:
    """Build an inverted index from topics/themes to guests who discussed them."""
    topic_map = defaultdict(lambda: {
        "guests": [],
        "frameworks": [],
        "episodes": [],
    })

    for ep in episodes:
        guest = ep.get("guest", {})
        name = normalize_name(guest.get("name", "Unknown"))
        title = ep.get("episode_title", "Unknown Episode")
        topics = ep.get("core_topics", [])

        for topic in topics:
            topic_lower = topic.lower().strip()
            entry = topic_map[topic_lower]

            # Track which guests discussed this topic
            guest_names = [g["name"] for g in entry["guests"]]
            if name not in guest_names:
                entry["guests"].append({
                    "name": name,
                    "role": guest.get("role", ""),
                })

            entry["episodes"].append(title)

        # Also index frameworks by name
        for fw in ep.get("frameworks_and_mental_models", []):
            fw_name = fw.get("name", "").lower().strip()
            if fw_name:
                entry = topic_map[fw_name]
                guest_names = [g["name"] for g in entry["guests"]]
                if name not in guest_names:
                    entry["guests"].append({
                        "name": name,
                        "role": guest.get("role", ""),
                    })
                entry["frameworks"].append({
                    "name": fw.get("name", ""),
                    "description": fw.get("description", ""),
                    "source": name,
                })
                entry["episodes"].append(title)

    # Deduplicate episode lists, add counts
    result = {}
    for topic, data in sorted(topic_map.items()):
        data["episodes"] = sorted(set(data["episodes"]))
        data["episode_count"] = len(data["episodes"])
        data["guest_count"] = len(data["guests"])
        result[topic] = data

    return result


def find_disagreements(profiles: dict) -> list[dict]:
    """Identify pairs of guests who hold opposing views on the same topic.

    Heuristic: look for contrarian views that reference similar keywords,
    and for product strategy insights that offer opposing recommendations
    on the same topic.
    """
    disagreements = []
    contrarian_entries = []

    for name, profile in profiles.items():
        for cv in profile.get("contrarian_views", []):
            contrarian_entries.append({
                "guest": name,
                "view": cv["view"],
                "episode": cv["episode"],
            })

    # Simple keyword-overlap heuristic for finding related contrarian views
    for i, a in enumerate(contrarian_entries):
        a_words = set(a["view"].lower().split())
        for b in contrarian_entries[i + 1:]:
            if a["guest"] == b["guest"]:
                continue
            b_words = set(b["view"].lower().split())
            # Look for meaningful word overlap (excluding stopwords)
            stopwords = {"the", "a", "an", "is", "are", "was", "were", "be",
                         "been", "being", "have", "has", "had", "do", "does",
                         "did", "will", "would", "could", "should", "may",
                         "might", "can", "shall", "to", "of", "in", "for",
                         "on", "with", "at", "by", "from", "as", "into",
                         "through", "during", "before", "after", "above",
                         "below", "between", "and", "but", "or", "not",
                         "no", "nor", "so", "yet", "both", "either",
                         "neither", "each", "every", "all", "any", "few",
                         "more", "most", "other", "some", "such", "than",
                         "too", "very", "just", "about", "it", "its",
                         "that", "this", "these", "those", "i", "you",
                         "he", "she", "we", "they", "me", "him", "her",
                         "us", "them", "my", "your", "his", "our", "their"}
            a_content = a_words - stopwords
            b_content = b_words - stopwords
            overlap = a_content & b_content
            if len(overlap) >= 3:
                disagreements.append({
                    "topic_keywords": sorted(overlap),
                    "guest_a": a["guest"],
                    "view_a": a["view"],
                    "episode_a": a["episode"],
                    "guest_b": b["guest"],
                    "view_b": b["view"],
                    "episode_b": b["episode"],
                })

    return disagreements


def main():
    episodes = load_episodes()
    if not episodes:
        logger.error("No episode analyses found in %s. Run analyze_episodes.py first.", EPISODES_DIR)
        return 1

    logger.info("Loaded %d episode analyses.", len(episodes))

    # Build guest profiles
    profiles = build_guest_profiles(episodes)
    profiles_path = OUTPUT_DIR / "guest_profiles.json"
    profiles_path.write_text(
        json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved %d guest profiles to %s", len(profiles), profiles_path)

    # Build topic index
    topic_index = build_topic_index(episodes)
    index_path = OUTPUT_DIR / "topic_index.json"
    index_path.write_text(
        json.dumps(topic_index, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved %d topic entries to %s", len(topic_index), index_path)

    # Find disagreements
    disagreements = find_disagreements(profiles)
    disagree_path = OUTPUT_DIR / "disagreements.json"
    disagree_path.write_text(
        json.dumps(disagreements, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Found %d potential disagreements, saved to %s", len(disagreements), disagree_path)

    # Summary stats
    guests_with_multiple = sum(1 for p in profiles.values() if p["episode_count"] > 1)
    total_frameworks = sum(len(p["frameworks"]) for p in profiles.values())
    total_positions = sum(len(p["key_positions"]) for p in profiles.values())
    logger.info("=" * 60)
    logger.info("Unique guests: %d (%d with multiple episodes)", len(profiles), guests_with_multiple)
    logger.info("Total frameworks extracted: %d", total_frameworks)
    logger.info("Total strategic positions: %d", total_positions)
    logger.info("Topic index entries: %d", len(topic_index))

    return 0


if __name__ == "__main__":
    sys.exit(main())
