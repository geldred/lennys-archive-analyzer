#!/usr/bin/env python3
"""Generate a structured debate between Lenny's Podcast guests about your
product idea, strategy, or artifact.

Usage:
    # Interactive (recommended first time — walks you through options)
    python debate.py

    # One-shot with defaults (product team review, medium heat)
    python debate.py "Should we build a marketplace or a SaaS tool?"

    # Full options
    python debate.py "Our pricing page has 4 tiers" --mode exec-review --heat 4

    # Read a file as input (PRD, pitch doc, etc.)
    python debate.py --file my_prd.md --mode product-review --heat 3

    # Save output to file
    python debate.py "PLG vs sales-led?" --output debate_output.md

Prerequisites:
    - Run build_embeddings.py first (vector index must exist)
    - Run build_profiles.py first (guest profiles must exist)
"""

import argparse
import json
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env", override=True)

import anthropic
import numpy as np
import voyageai

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL = "claude-sonnet-5"
EMBEDDINGS_DIR = Path(__file__).parent / "output" / "embeddings"
PROFILES_PATH = Path(__file__).parent / "output" / "guest_profiles.json"
PANEL_SIZE = 4
SEARCH_DEPTH = 80  # how many chunks to pull for guest selection
MAX_TOKENS = 16384  # 8192 truncates the closing section on 5-6 person panels

# ---------------------------------------------------------------------------
# Conversation modes — each defines format and framing
# ---------------------------------------------------------------------------
MODES = {
    "product-review": {
        "label": "Product Team Review",
        "description": "Practical, trade-offs focused. 'What would we actually ship?'",
        "format_prompt": """\
Format this as a product team review meeting. Each panelist should:
- React to the idea as if they're on the product team evaluating it
- Focus on practical trade-offs, implementation concerns, and what they'd actually ship
- Reference specific companies or products where they've seen similar decisions play out
- End with a concrete recommendation: build, iterate, or rethink

Close with a "Decision Summary" section: where the panel agrees, where they disagree,
and the 2-3 things the user should figure out before moving forward.""",
    },
    "academic-debate": {
        "label": "Academic Debate",
        "description": "Structured thesis-antithesis-synthesis. Evidence-heavy.",
        "format_prompt": """\
Format this as a structured academic debate. Each panelist should:
- State a clear thesis about the user's question
- Support it with evidence, frameworks, and data from their experience
- Directly engage with other panelists' arguments (agree, refute, or build upon)
- Cite specific frameworks or mental models by name

Close with a "Synthesis" section that identifies the core tension, maps the
argument space, and states what would need to be true for each position to be correct.""",
    },
    "exec-review": {
        "label": "Executive / Board Review",
        "description": "High-level, strategic, risk-focused, numbers-oriented.",
        "format_prompt": """\
Format this as an executive strategy review. Each panelist should:
- Think at the level of company strategy, not feature details
- Focus on market positioning, competitive dynamics, and risk
- Reference metrics, benchmarks, and unit economics where relevant
- Challenge assumptions about market size, timing, and defensibility

Close with a "Board Memo" section: a 3-paragraph summary a CEO could send to
their board, capturing the key strategic question, the range of options, and
the recommended path with explicit risks and milestones.""",
    },
    "dinner-party": {
        "label": "Dinner Party",
        "description": "Loose, tangential, storytelling. Ideas bounce around.",
        "format_prompt": """\
Format this as a dinner party conversation — loose, meandering, full of stories.
Each panelist should:
- Speak naturally, tell stories from their experience, go on tangents
- Build on each other's ideas rather than formally debating
- Share "you know what this reminds me of..." connections
- Be personal — share failures, surprises, things they got wrong
- Occasionally disagree, but in the way friends argue over wine, not podiums

Don't force structure. Let the conversation breathe. End with the kind of
insight that only emerges from an unplanned conversation — the non-obvious
connection that none of them would have reached alone.""",
    },
    "roast": {
        "label": "The Roast",
        "description": "Adversarial stress-test. Poke every hole.",
        "format_prompt": """\
Format this as an adversarial roast / red team session. Each panelist should:
- Actively try to break the idea — find the fatal flaw
- Attack from their specific domain of expertise
- Be direct and unsparing, but substantive (not mean for the sake of it)
- Reference specific examples of similar ideas that failed and why
- One panelist should play "reluctant defender" — try to save the idea but
  honestly flag where even the defense falls apart

Close with a "Damage Report" section: rank the criticisms by severity (fatal,
serious, manageable, cosmetic) and identify the 1-2 things that would need
to change for the idea to survive.""",
    },
}

# ---------------------------------------------------------------------------
# Heat levels — independent tone modifiers
# ---------------------------------------------------------------------------
HEAT_LEVELS = {
    1: {
        "label": "Measured",
        "emoji": "🧊",
        "prompt": "Tone: diplomatic and balanced. Find common ground. Hedge disagreements gently. Prioritize being constructive over being provocative.",
    },
    2: {
        "label": "Warm",
        "emoji": "🌤️",
        "prompt": "Tone: friendly but honest. Don't hide disagreements, but frame them constructively. Use phrases like 'I see it differently' rather than 'that's wrong.'",
    },
    3: {
        "label": "Direct",
        "emoji": "🔥",
        "prompt": "Tone: direct and honest. State disagreements clearly. Don't soften feedback unnecessarily. Each panelist should take a clear position and defend it.",
    },
    4: {
        "label": "Heated",
        "emoji": "🌶️",
        "prompt": "Tone: heated and passionate. Panelists feel strongly and show it. Interrupt each other's logic. Call out weak reasoning. Push back hard on assumptions. This is a real argument between people who care.",
    },
    5: {
        "label": "Scorching",
        "emoji": "🌋",
        "prompt": "Tone: no-holds-barred. Panelists are brutally honest. They call out bad ideas, sloppy thinking, and unfounded assumptions directly. They use strong language. They say what everyone's thinking but nobody wants to say. This should make the reader slightly uncomfortable — that's how you know the feedback is real.",
    },
}


# ---------------------------------------------------------------------------
# Vector index (reused from query_embeddings.py)
# ---------------------------------------------------------------------------

class VectorIndex:
    """Simple in-memory vector index backed by numpy."""

    def __init__(self, vectors_path: Path, metadata_path: Path):
        self.vectors = np.load(vectors_path)
        with open(metadata_path, encoding="utf-8") as f:
            self.metadata = json.load(f)

    def search(self, query_vector: np.ndarray, top_k: int = 50) -> list[dict]:
        similarities = self.vectors @ query_vector
        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score <= 0:
                break
            results.append({
                "score": score,
                **self.metadata[idx],
            })
        return results


# ---------------------------------------------------------------------------
# Panel selection
# ---------------------------------------------------------------------------

def select_panel(
    search_results: list[dict],
    profiles: dict,
    panel_size: int = PANEL_SIZE,
) -> list[dict]:
    """Select a diverse panel of guests from search results.

    Strategy: score guests by relevance, then pick greedily with a diversity
    penalty for overlapping expertise areas.
    """
    # Group chunks by guest and compute relevance scores
    guest_chunks = defaultdict(list)
    for r in search_results:
        guest = r["metadata"].get("guest", "Unknown")
        guest_chunks[guest].append(r)

    # Score each guest: weighted combination of chunk count and avg similarity
    guest_scores = {}
    for guest, chunks in guest_chunks.items():
        if guest.lower() in ("unknown", "", "multiple guests", "multiple experts", "multiple community members"):
            continue
        avg_score = sum(c["score"] for c in chunks) / len(chunks)
        # Bonus for having multiple relevant chunks (breadth of relevance)
        breadth_bonus = min(len(chunks) / 5, 1.0)  # caps at 5 chunks
        guest_scores[guest] = {
            "relevance": avg_score + (breadth_bonus * 0.1),
            "chunk_count": len(chunks),
            "chunks": chunks,
            "expertise": set(),
        }

        # Pull expertise from profiles for diversity scoring
        # Normalize guest name for profile lookup
        for profile_name, profile in profiles.items():
            if profile_name.lower() == guest.lower():
                guest_scores[guest]["expertise"] = set(
                    profile.get("expertise_areas", [])
                )
                break

    # Greedy selection with diversity penalty
    selected = []
    selected_expertise = set()

    candidates = sorted(
        guest_scores.items(),
        key=lambda x: x[1]["relevance"],
        reverse=True,
    )

    for guest, data in candidates:
        if len(selected) >= panel_size:
            break

        # Diversity penalty: reduce score if this guest's expertise overlaps
        # heavily with already-selected panelists
        if selected_expertise:
            overlap = len(data["expertise"] & selected_expertise)
            total = max(len(data["expertise"]), 1)
            diversity_penalty = (overlap / total) * 0.3
            adjusted_score = data["relevance"] - diversity_penalty
        else:
            adjusted_score = data["relevance"]

        # Skip if adjusted score is too low (guest isn't relevant enough)
        if adjusted_score < 0.1 and len(selected) >= 2:
            continue

        selected.append({
            "name": guest,
            "relevance_score": round(data["relevance"], 4),
            "chunk_count": data["chunk_count"],
            "top_chunks": sorted(
                data["chunks"], key=lambda c: c["score"], reverse=True
            )[:5],  # keep top 5 most relevant chunks per guest
        })
        selected_expertise.update(data["expertise"])

    return selected


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def build_debate_prompt(
    user_input: str,
    panel: list[dict],
    profiles: dict,
    mode: str,
    heat: int,
) -> tuple[str, str]:
    """Build the system prompt and user message for the debate.

    Returns (system_prompt, user_message).
    """
    mode_config = MODES[mode]
    heat_config = HEAT_LEVELS[heat]

    # Build panelist context blocks
    panelist_blocks = []
    for i, p in enumerate(panel, 1):
        name = p["name"]

        # Find their profile
        profile = None
        for pname, pdata in profiles.items():
            if pname.lower() == name.lower():
                profile = pdata
                break

        block = f"### Panelist {i}: {name}\n"
        if profile:
            roles = profile.get("roles", [])
            if roles:
                block += f"Role: {roles[-1]}\n"  # most recent role
            expertise = profile.get("expertise_areas", [])
            if expertise:
                block += f"Expertise: {', '.join(expertise[:8])}\n"
            episode_count = profile.get("episode_count", 0)
            block += f"Episodes in archive: {episode_count}\n"

            # Include their contrarian views for flavor
            contrarian = profile.get("contrarian_views", [])
            if contrarian:
                block += f"Known contrarian positions:\n"
                for cv in contrarian[:3]:
                    view = cv.get("view", "") if isinstance(cv, dict) else str(cv)
                    block += f"  - {view}\n"

        # Include their most relevant chunks for this specific question
        block += f"\nRelevant positions for this discussion:\n"
        for chunk in p["top_chunks"]:
            block += f"  - [{chunk['chunk_type']}] {chunk['text']}\n"
            evidence = chunk.get("raw", {}).get("evidence", "")
            if evidence:
                block += f"    Quote: \"{evidence}\"\n"

        panelist_blocks.append(block)

    panelists_context = "\n\n".join(panelist_blocks)

    system_prompt = f"""\
You are simulating a panel discussion between {len(panel)} product experts.
Each panelist is a REAL person who has appeared on Lenny's Podcast or in Lenny's
Newsletter. You have their actual positions, frameworks, and quotes below.

CRITICAL RULES:
1. Each panelist must speak in a voice consistent with their known positions and
   style. Do NOT make up positions they haven't expressed.
2. Ground every substantive claim in their actual frameworks or evidence from the
   archive. Use their real quotes where possible.
3. When a panelist would plausibly NOT have a strong opinion on something, have
   them say so — "that's outside my area, but..." is better than fabrication.
4. If panelists genuinely disagree based on their real positions, lean INTO the
   disagreement. That's where the value is.
5. Each panelist should feel like a distinct voice — different vocabulary,
   different framing, different concerns.

{heat_config['prompt']}

{mode_config['format_prompt']}

---

## Panelist Profiles and Positions

{panelists_context}
"""

    user_message = f"""\
Here is the product idea / question / artifact for the panel to discuss:

---
{user_input}
---

Generate the {mode_config['label'].lower()} now. Make sure each panelist speaks
at least twice and engages with what others have said."""

    return system_prompt, user_message


# ---------------------------------------------------------------------------
# Interactive setup
# ---------------------------------------------------------------------------

def interactive_setup() -> tuple[str, str, int]:
    """Walk the user through selecting their question, mode, and heat level."""
    print("\n" + "=" * 60)
    print("  🎙️  LENNY'S PANEL — Guest Debate Generator")
    print("=" * 60)

    # Get the question
    print("\nWhat would you like the panel to discuss?")
    print("(Paste a question, idea, or strategy. For longer input, use --file)\n")
    lines = []
    print("  > ", end="", flush=True)
    while True:
        try:
            line = input()
        except EOFError:
            break
        if lines and line.strip() == "":
            break  # blank line after first line ends input
        lines.append(line)
        if not lines[-1]:  # first line can't be blank
            continue
        # For single-line input, don't wait for more
        if len(lines) == 1:
            break
    user_input = "\n".join(lines).strip()
    if not user_input:
        print("No input provided. Exiting.")
        sys.exit(0)

    # Select mode
    print("\n── Conversation Type ──────────────────────────")
    mode_keys = list(MODES.keys())
    for i, key in enumerate(mode_keys, 1):
        m = MODES[key]
        print(f"  {i}. {m['label']:<25} {m['description']}")
    print()
    while True:
        choice = input("  Pick a number [default: 1 — Product Team Review]: ").strip()
        if not choice:
            mode = mode_keys[0]
            break
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(mode_keys):
                mode = mode_keys[idx]
                break
        except ValueError:
            pass
        print("  Invalid choice, try again.")

    # Select heat
    print("\n── Heat Level ────────────────────────────────")
    for level, config in HEAT_LEVELS.items():
        print(f"  {level}. {config['emoji']} {config['label']}")
    print()
    while True:
        choice = input("  Pick 1-5 [default: 3 — Direct]: ").strip()
        if not choice:
            heat = 3
            break
        try:
            h = int(choice)
            if 1 <= h <= 5:
                heat = h
                break
        except ValueError:
            pass
        print("  Invalid choice, try again.")

    return user_input, mode, heat


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate a panel debate between Lenny's Podcast guests"
    )
    parser.add_argument(
        "question", nargs="?", default=None,
        help="The question or idea for the panel (omit for interactive mode)",
    )
    parser.add_argument(
        "--file", "-f", default=None,
        help="Read input from a file (PRD, pitch doc, etc.)",
    )
    parser.add_argument(
        "--mode", "-m", default="product-review",
        choices=list(MODES.keys()),
        help="Conversation type (default: product-review)",
    )
    parser.add_argument(
        "--heat", type=int, default=3, choices=[1, 2, 3, 4, 5],
        help="Heat level 1-5 (default: 3)",
    )
    parser.add_argument(
        "--panel-size", type=int, default=PANEL_SIZE,
        help=f"Number of panelists (default: {PANEL_SIZE})",
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="Save output to file instead of printing",
    )
    parser.add_argument(
        "--show-panel", action="store_true",
        help="Show the selected panel and ask for confirmation before generating",
    )
    parser.add_argument(
        "--guests", nargs="+", default=None,
        help="Override panel: specify guest names (e.g. --guests 'Jag Duggal' 'Sarah Tavel')",
    )
    parser.add_argument(
        "--model", default=MODEL,
        help=f"Claude model to use (default: {MODEL})",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=MAX_TOKENS,
        help=f"Max output tokens (default: {MAX_TOKENS}). Raise for large panels — "
             "a truncated debate loses the closing section.",
    )
    args = parser.parse_args()

    # Determine input
    if args.file:
        user_input = Path(args.file).read_text(encoding="utf-8").strip()
        mode = args.mode
        heat = args.heat
    elif args.question:
        user_input = args.question
        mode = args.mode
        heat = args.heat
    else:
        user_input, mode, heat = interactive_setup()

    mode_config = MODES[mode]
    heat_config = HEAT_LEVELS[heat]

    print(f"\n  Mode: {mode_config['label']}")
    print(f"  Heat: {heat_config['emoji']} {heat_config['label']}")
    print(f"  Input: {user_input[:80]}{'...' if len(user_input) > 80 else ''}")

    # Load embeddings index
    vectors_path = EMBEDDINGS_DIR / "vectors.npy"
    metadata_path = EMBEDDINGS_DIR / "metadata.json"
    if not vectors_path.exists():
        print("\n  Error: Vector index not found. Run build_embeddings.py first.", file=sys.stderr)
        return 1

    print("\n  Loading vector index...")
    index = VectorIndex(vectors_path, metadata_path)

    # Load guest profiles
    if not PROFILES_PATH.exists():
        print("\n  Error: Guest profiles not found. Run build_profiles.py first.", file=sys.stderr)
        return 1

    with open(PROFILES_PATH, encoding="utf-8") as f:
        profiles = json.load(f)

    # Embed the user's question and search
    print("  Searching for relevant guest positions...")
    vo = voyageai.Client()
    result = vo.embed([user_input], model="voyage-3-large", input_type="query")
    query_vec = np.array(result.embeddings[0], dtype=np.float32)
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec /= norm

    search_results = index.search(query_vec, top_k=SEARCH_DEPTH)

    # Select panel — either auto or manual override
    if args.guests:
        # Manual override: build panel entries for specified guests
        panel = []
        for guest_name in args.guests:
            # Find matching chunks from search results
            guest_chunks = [r for r in search_results
                           if r["metadata"].get("guest", "").lower() == guest_name.lower()]
            # If no chunks from search, still include with dummy data
            if not guest_chunks:
                # Try fuzzy match
                for r in search_results:
                    rg = r["metadata"].get("guest", "")
                    if guest_name.lower() in rg.lower() or rg.lower() in guest_name.lower():
                        guest_chunks.append(r)
            panel.append({
                "name": guest_name,
                "relevance_score": round(
                    sum(c["score"] for c in guest_chunks) / max(len(guest_chunks), 1), 4
                ),
                "chunk_count": len(guest_chunks),
                "top_chunks": sorted(
                    guest_chunks, key=lambda c: c["score"], reverse=True
                )[:5],
            })
        print(f"\n  ── Panel override: {len(panel)} guests ──")
    else:
        panel = select_panel(search_results, profiles, args.panel_size)
    if len(panel) < 2:
        print("\n  Error: Not enough relevant guests found. Try a broader question.", file=sys.stderr)
        return 1

    # Display panel
    print(f"\n  ── Panel ({len(panel)} guests) ──────────────────────────")
    for i, p in enumerate(panel, 1):
        # Look up role from profiles
        role = ""
        for pname, pdata in profiles.items():
            if pname.lower() == p["name"].lower():
                roles = pdata.get("roles", [])
                role = roles[-1] if roles else ""
                break
        print(f"  {i}. {p['name']:<30} {role}")
        print(f"     {p['chunk_count']} relevant positions, score: {p['relevance_score']:.3f}")
    print()

    # Confirm if --show-panel
    if args.show_panel:
        confirm = input("  Generate debate? [Y/n]: ").strip().lower()
        if confirm in ("n", "no"):
            print("  Cancelled.")
            return 0

    # Build prompt
    system_prompt, user_message = build_debate_prompt(
        user_input, panel, profiles, mode, heat,
    )

    # Call Claude
    print("  Generating debate...")
    print("  (This takes 30-60 seconds)\n")

    client = anthropic.Anthropic()
    response = client.messages.create(
        model=args.model,
        max_tokens=args.max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )

    # Newer models can return thinking blocks before the text block, so take
    # the first text block rather than assuming it's at index 0.
    output = next(
        (b.text for b in response.content if getattr(b, "type", None) == "text"),
        None,
    )
    if output is None:
        print("  Error: no text block in response.", file=sys.stderr)
        return 1

    # Add header. Collapse the excerpt to one line first — a multi-line value
    # here defeats textwrap.dedent and the whole header renders as a code block.
    excerpt = " ".join(user_input.split())[:200]
    header = textwrap.dedent(f"""\
    # 🎙️ Lenny's Panel: {mode_config['label']}
    **Heat:** {heat_config['emoji']} {heat_config['label']} ({heat}/5)
    **Panelists:** {', '.join(p['name'] for p in panel)}
    **Question:** {excerpt}

    ---

    """)
    full_output = header + output

    # Token usage
    usage_note = (
        f"\n\n---\n*Generated with Lenny's Panel. "
        f"Tokens: {response.usage.input_tokens:,} in / "
        f"{response.usage.output_tokens:,} out*\n"
    )
    full_output += usage_note

    # Output
    if args.output:
        Path(args.output).write_text(full_output, encoding="utf-8")
        print(f"  Saved to {args.output}")
    else:
        print("=" * 60)
        print(full_output)
        print("=" * 60)

    print(f"\n  Done. ({response.usage.input_tokens:,} input + {response.usage.output_tokens:,} output tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
