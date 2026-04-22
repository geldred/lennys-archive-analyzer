Search Lenny Rachitsky's newsletter and podcast archive (638 analyzed episodes) for insights on: **$ARGUMENTS**

The archive data is pre-computed and lives in `output/`. No API keys needed — you are the AI.

## Step 1: Find relevant topics and guest experts

Run this Python script from the project root:

```python
import json, re

query = """$ARGUMENTS"""
stopwords = {
    'the','a','an','and','or','is','in','of','to','how','what','why','for',
    'should','would','do','i','we','my','your','it','be','this','that','are',
    'as','at','with','can','have','more','just','like','than','about','which',
    'when','if','by','so','but','not','you','all','had','get','was','from','does'
}
qwords = set(re.findall(r'\b\w{3,}\b', query.lower())) - stopwords

with open('output/topic_index.json') as f:
    index = json.load(f)

scored = []
for topic, data in index.items():
    twords = set(re.findall(r'\b\w{3,}\b', topic.lower()))
    ep_words = set(re.findall(r'\b\w{3,}\b', ' '.join(data.get('episodes', [])).lower()))
    score = len(qwords & twords) * 3 + len(qwords & ep_words)
    if score > 0:
        scored.append((score, topic, data))

scored.sort(reverse=True)

# Collect top guests (filter out meta-entries)
noise = {'Multiple Guests', 'Multiple Experts', 'Lenny Rachitsky'}
guest_names = []
seen = set()
print("TOP MATCHING TOPICS:")
for score, topic, data in scored[:15]:
    g_names = [g['name'] for g in data.get('guests', []) if g['name'] not in noise]
    print(f"  [{score}] {topic}")
    if g_names:
        print(f"        experts: {', '.join(g_names[:2])}")
    for g in data.get('guests', []):
        if g['name'] not in seen and g['name'] not in noise:
            guest_names.append(g['name'])
            seen.add(g['name'])

print(f"\nGUESTS TO PROFILE: {json.dumps(guest_names[:8])}")

# Immediately read those profiles
with open('output/guest_profiles.json') as f:
    profiles = json.load(f)

print("\n" + "="*70)
print("EXPERT PROFILES")
print("="*70)

for name in guest_names[:5]:
    if name not in profiles:
        continue
    p = profiles[name]
    print(f"\n--- {name} ---")
    print(f"Role: {(p.get('roles') or [''])[0]}")

    fws = p.get('frameworks', [])
    if fws:
        print("\nFRAMEWORKS:")
        for fw in fws[:3]:
            print(f"  [{fw.get('name', '')}]")
            print(f"    What: {fw.get('description', '')[:300]}")
            if fw.get('application'):
                print(f"    How:  {fw['application'][:200]}")

    positions = p.get('key_positions', [])
    if positions:
        print("\nKEY POSITIONS:")
        for kp in positions[:3]:
            print(f"  • {kp.get('insight', '')[:280]}")
            if kp.get('reasoning'):
                print(f"    Why: {kp['reasoning'][:180]}")

    contrarian = p.get('contrarian_views', [])
    if contrarian:
        print("\nCONTRARIAN TAKES:")
        for cv in contrarian[:2]:
            print(f"  ↯ {cv.get('view', '')[:250]}")
```

## Step 2: Read the synthesis report

Read `output/synthesis.md` and scan for sections most relevant to the query — look for matching themes, frameworks, and quoted experts.

## Step 3: Write your response

Using everything you gathered, write a structured response:

**TL;DR** — 2–3 sentence direct answer, no hedging

**Key Frameworks** — the most useful mental models from the archive, with the expert's name and how to actually apply each one

**What the experts say** — specific perspectives from named guests, with direct quotes where available

**The counterintuitive takes** — surprising or contrarian views that challenge the obvious answer

**What to do** — 3–5 concrete next actions grounded in what the archive actually recommends

Attribute every claim to a specific person or episode. Be direct and specific — this is expert advice, not generic best practices.
