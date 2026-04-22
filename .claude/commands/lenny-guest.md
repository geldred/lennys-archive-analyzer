Look up **$ARGUMENTS** in Lenny's archive and present everything the archive captured about them.

The archive has profiles of 347 guests extracted from 638 analyzed episodes. No API keys needed.

## Step 1: Find the guest

Run this Python script from the project root:

```python
import json, re

query = """$ARGUMENTS""".lower().strip()

with open('output/guest_profiles.json') as f:
    profiles = json.load(f)

# Exact match first, then partial, then word overlap
exact   = [n for n in profiles if n.lower() == query]
partial = [n for n in profiles if query in n.lower() and n not in exact]
by_word = [n for n in profiles
           if any(w in n.lower() for w in query.split() if len(w) > 2)
           and n not in exact and n not in partial]

matches = exact + partial + by_word

if not matches:
    print(f"No guest found matching '{query}'.")
    print("\nAll guests in the archive:")
    for name in sorted(profiles.keys()):
        print(f"  {name}")
else:
    if len(matches) > 1:
        print(f"Multiple matches found: {matches[:5]}")
        print(f"Using: {matches[0]}\n")

    name = matches[0]
    p = profiles[name]

    print(f"GUEST: {name}")
    print(f"EPISODE COUNT: {p.get('episode_count', '?')}")
    print(f"MOST RECENT: {p.get('most_recent_date', '?')}")
    print(f"ROLES: {json.dumps(p.get('roles', []))}")
    print(f"EXPERTISE: {json.dumps(p.get('expertise_areas', []))}")

    print("\nEPISODE TITLES:")
    for ep in p.get('episodes', [])[:8]:
        title = ep.get('title', ep) if isinstance(ep, dict) else ep
        print(f"  - {title}")

    print("\nFRAMEWORKS:")
    for fw in p.get('frameworks', []):
        print(f"\n  [{fw.get('name', '')}]")
        print(f"    {fw.get('description', '')[:400]}")
        if fw.get('application'):
            print(f"    How to apply: {fw['application'][:300]}")
        if fw.get('evidence'):
            print(f"    In their words: \"{fw['evidence'][:250]}\"")

    print("\nKEY POSITIONS:")
    for kp in p.get('key_positions', []):
        print(f"\n  POSITION: {kp.get('insight', '')[:350]}")
        if kp.get('reasoning'):
            print(f"  Why: {kp['reasoning'][:250]}")
        if kp.get('evidence'):
            print(f"  Quote: \"{kp['evidence'][:200]}\"")

    print("\nGROWTH INSIGHTS:")
    for gi in p.get('growth_insights', [])[:6]:
        print(f"  • {str(gi)[:300]}")

    print("\nLEADERSHIP INSIGHTS:")
    for li in p.get('leadership_insights', [])[:5]:
        print(f"  • {str(li)[:300]}")

    print("\nCOMPANY BUILDING:")
    for cb in p.get('company_building', [])[:4]:
        print(f"  • {str(cb)[:300]}")

    print("\nCONTRARIAN VIEWS:")
    for cv in p.get('contrarian_views', []):
        print(f"\n  ↯ {cv.get('view', '')[:350]}")
        if cv.get('reasoning'):
            print(f"    {cv['reasoning'][:200]}")

    print("\nRECOMMENDED RESOURCES:")
    for r in p.get('recommended_resources', [])[:8]:
        print(f"  • {str(r)[:200]}")
```

## Step 2: Present the profile

Format everything from Step 1 into a clean, readable guest profile:

**[Guest Name]**
*[Their role / company — most recent]*

**Who they are** — 2–3 sentences on their background and why they're in the archive

**Their appearances** — episodes they featured in

**Core Frameworks** — each framework with name, what it is, and how to apply it (with direct quotes where available)

**Key Positions** — their strongest, most specific views, with their reasoning

**Growth & Metrics** — specific numbers, benchmarks, and growth insights they shared

**Leadership & Career** — their philosophy on management, hiring, and career growth

**The Contrarian Takes** — where they push back on conventional product/growth wisdom

**Recommended reading/listening** — what they told people to read

Use direct quotes from the archive wherever they're vivid. If the profile is thin (low episode count), note that.
