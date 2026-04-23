# Lenny's Archive — Claude Code Skills

Three slash commands for querying 638 analyzed episodes of Lenny Rachitsky's newsletter and podcast. No API keys needed — everything runs against pre-computed local data.

## Setup

1. Clone the repo and open **this folder** (`lenny-skill/`) as your project root in Claude Code:

   ```bash
   git clone https://github.com/geldred/lennys-archive-analyzer.git
   cd lennys-archive-analyzer/lenny-skill
   claude  # opens Claude Code in this directory
   ```

2. The three skills are immediately available as slash commands. No configuration needed.

---

## Commands

### `/lenny-search <question>`

Search for frameworks and expert insights on any product, growth, or leadership topic.

```
/lenny-search how should I price a developer tool?
/lenny-search what's the best way to find product-market fit?
/lenny-search how do I build a marketplace from zero supply?
```

Returns: TL;DR, key frameworks (with who advocates for them), expert perspectives, counterintuitive takes, and concrete next steps — all cited by name.

---

### `/lenny-debate <question> [--mode <mode>]`

Generate a panel debate between archive guests on your question.

```
/lenny-debate marketplace vs SaaS -- exec-review
/lenny-debate should PMs learn to code?
/lenny-debate how do you know when you have product-market fit? -- roast
/lenny-debate building a growth team -- dinner-party
```

**Modes** (include in your query, default is `dinner-party`):
| Mode | Style |
|---|---|
| `dinner-party` | Relaxed but sharp; war stories, interruptions, tangents |
| `product-review` | Practical trade-offs; what would we actually ship? |
| `exec-review` | Strategy, market position, risk, numbers |
| `academic-debate` | Thesis/antithesis/synthesis; evidence-heavy |
| `roast` | Adversarial red-team; every position gets attacked |

Panelists are selected by relevance to your question from 347 guest profiles. Documented disagreements between guests are surfaced and used.

---

### `/lenny-guest <name>`

Look up a specific guest's frameworks, key positions, and contrarian views from the archive.

```
/lenny-guest Andrew Chen
/lenny-guest Julie Zhuo
/lenny-guest Shreyas Doshi
```

Partial name matching works — `/lenny-guest chen` will find Andrew Chen. If no match, it lists all 347 guests.

---

## What's in this folder

```
.claude/commands/      ← the three skill files (Claude Code picks these up automatically)
output/
  guest_profiles.json  ← 347 guest profiles with frameworks, positions, contrarian views
  topic_index.json     ← ~4,000 topic/framework entries mapped to guests and episodes
  disagreements.json   ← 4,367 documented view conflicts between guests
  synthesis.md         ← cross-archive thematic synthesis of all 638 episodes
```

The skills read these files at query time. No internet connection, no API keys.
