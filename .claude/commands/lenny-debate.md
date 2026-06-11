Generate a panel debate from Lenny's archive on: **$ARGUMENTS**

The archive has profiles of 347 guests with their real frameworks, positions, and contrarian views. No API keys needed — you are the AI generating the debate.

## Debate modes (include in your arguments to select, default: dinner-party)
- `product-review` — practical trade-offs, what would we actually ship?
- `exec-review` — strategy, market position, risk, numbers
- `academic-debate` — thesis/antithesis/synthesis, evidence-heavy
- `dinner-party` — loose storytelling, personal failures, surprising tangents
- `roast` — adversarial red-team, poke every hole in every position

## Step 1: Find the right panelists

Run this Python script from the project root:

```python
import json, re

query = """$ARGUMENTS"""
# Remove mode keywords from matching
mode_words = {'product-review', 'exec-review', 'academic-debate', 'dinner-party', 'roast'}
stopwords = {
    'the','a','an','and','or','is','in','of','to','how','what','why','for',
    'should','would','do','i','we','my','your','it','be','this','that','are',
    'as','at','with','can','have','more','just','like','than','about','which',
    'when','if','by','so','but','not','you','all','had','get','was','from','does'
} | mode_words
qwords = set(re.findall(r'\b\w{3,}\b', query.lower())) - stopwords

with open('output/topic_index.json') as f:
    index = json.load(f)

# Score each guest by how many relevant topics they cover
noise = {'Multiple Guests', 'Multiple Experts', 'Lenny Rachitsky'}
guest_scores = {}
guest_roles = {}
guest_topics = {}

for topic, data in index.items():
    twords = set(re.findall(r'\b\w{3,}\b', topic.lower()))
    score = len(qwords & twords)
    if score > 0:
        for g in data.get('guests', []):
            if g['name'] in noise:
                continue
            name = g['name']
            guest_scores[name] = guest_scores.get(name, 0) + score
            guest_roles[name] = g.get('role', '')
            guest_topics.setdefault(name, []).append(topic)

ranked = sorted(guest_scores.items(), key=lambda x: -x[1])
print("RANKED PANELISTS:")
for name, score in ranked[:10]:
    print(f"  [{score}] {name}")
    print(f"        Role: {guest_roles.get(name, '')[:70]}")
    print(f"        Via topics: {', '.join(guest_topics[name][:3])}")

top4 = [name for name, _ in ranked[:4]]
print(f"\nSELECTED PANEL: {json.dumps(top4)}")
```

## Step 2: Read each panelist's full profile

```python
import json

panelists = # fill in the 4 names from Step 1

with open('output/guest_profiles.json') as f:
    profiles = json.load(f)

for name in panelists:
    if name not in profiles:
        print(f"[MISSING: {name}]")
        continue
    p = profiles[name]
    print(f"\n{'='*65}")
    print(f"{name}")
    print(f"{'='*65}")
    print(f"Role: {(p.get('roles') or [''])[0]}")
    print(f"Expertise: {', '.join(p.get('expertise_areas', [])[:6])}\n")

    print("KEY POSITIONS (what they actually believe):")
    for kp in p.get('key_positions', [])[:5]:
        print(f"  • {kp.get('insight', '')[:290]}")
        if kp.get('reasoning'):
            print(f"    → {kp['reasoning'][:180]}")

    print("\nFRAMEWORKS (how they think):")
    for fw in p.get('frameworks', [])[:3]:
        print(f"  [{fw.get('name', '')}] {fw.get('description', '')[:250]}")

    print("\nCONTRARIAN VIEWS (where they push back):")
    for cv in p.get('contrarian_views', [])[:3]:
        print(f"  ↯ {cv.get('view', '')[:260]}")

    print("\nGROWTH INSIGHTS:")
    for gi in p.get('growth_insights', [])[:2]:
        print(f"  ▲ {str(gi)[:250]}")
```

## Step 3: Find known tensions between these panelists

```python
import json

panelists = # same 4 names from Step 1

with open('output/disagreements.json') as f:
    all_disagreements = json.load(f)

panel_set = set(panelists)
relevant = [
    d for d in all_disagreements
    if d.get('guest_a') in panel_set and d.get('guest_b') in panel_set
]

print(f"KNOWN TENSIONS ({len(relevant)} found between panelists):")
for d in relevant[:8]:
    print(f"\n{d['guest_a']} vs {d['guest_b']}")
    print(f"  {d['guest_a']}: {d.get('view_a', '')[:200]}")
    print(f"  {d['guest_b']}: {d.get('view_b', '')[:200]}")
    print(f"  Shared keywords: {d.get('topic_keywords', [])}")
```

## Step 4: Generate the debate

Detect the mode from `$ARGUMENTS` (default: dinner-party). Write a vivid debate transcript using everything you read.

**Opening:** Brief scene-setting — who's in the room, what question is on the table.

**The debate:** Minimum 4–5 exchanges per panelist. Each person speaks in their authentic voice and argues from their real frameworks. Surface the tensions you found in Step 3. Don't let anyone agree too easily.

**Mode instructions:**
- `dinner-party` — relaxed but intellectually sharp; people interrupt, tell war stories, drop names
- `product-review` — structured, evidence-first; people bring data and ship decisions
- `exec-review` — high-stakes; market sizing, risk tolerance, competitive moats, "should we bet the company on this?"
- `academic-debate` — each person stakes a thesis and must defend it under pressure; cite specific companies/data
- `roast` — gloves off; each panelist attacks every other's position mercilessly, then their own

**Closing:** End on genuine tension or an unresolved question — don't wrap up too neatly.

Stay strictly within each person's documented views. You can extrapolate from their frameworks to the specific question, but never invent opinions they didn't hold.
