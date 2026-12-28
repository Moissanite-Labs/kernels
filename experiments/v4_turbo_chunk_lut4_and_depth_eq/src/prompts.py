SUITES = {
    "A": [
        """Apply a minimal code edit. Change the default radius from 12 to 18. Return the whole file in one Python code block, keeping all other text unchanged.

```python
from dataclasses import dataclass
from math import hypot


@dataclass(frozen=True)
class Reading:
    station: str
    east: float
    north: float
    value: float


def summarize(readings, center, radius=12):
    grouped = {}
    for reading in readings:
        dx = reading.east - center[0]
        dy = reading.north - center[1]
        if hypot(dx, dy) <= radius:
            grouped.setdefault(reading.station, []).append(reading.value)

    rows = []
    for station, values in sorted(grouped.items()):
        rows.append({
            "station": station,
            "count": len(values),
            "minimum": min(values),
            "maximum": max(values),
            "mean": sum(values) / len(values),
        })
    return rows
```""",
        """Extract only the CSV table from this shipping note. Preserve all rows and the header verbatim. Return plain CSV without commentary.

Loading bay 3, morning shift. Staging list follows.
crate,zone,product,units,handling
C107,west,ceramic cups,48,fragile
C108,west,enamel plates,30,standard
C109,east,lamp shades,12,fragile
C110,north,linen cloth,84,dry
C111,east,woven baskets,18,standard
C112,east,glass jars,72,fragile
C113,north,wool blankets,24,dry
C114,south,pine stools,16,standard
C115,west,baking dishes,36,fragile
C116,south,canvas bags,42,dry
C117,north,oak trays,17,standard
End of table. Recount the west section before departure.""",
        """From the retrieved archive, quote the complete paragraph about the ferry schedule exactly as written. Return just the paragraph.

[1] The village library acquired a map of the quarry in May.
[2] In the first week of October, the ferry began leaving the eastern landing at half past six each morning. The boat returned from the opposite shore shortly before eight, in time for the first train to the city. On market days the captain made a second crossing at noon to collect the growers and their empty crates. A handwritten notice above the ticket window asked travellers to carry small change and to keep the centre of the deck clear for bicycles. The last crossing on Friday was reserved for the crew of the lighthouse and their families. After the clocks changed, the morning departure moved back by half an hour. The return journey stayed at the same time until the end of November, when ice gathered along the edge of the landing and the service closed for winter.
[3] Three new benches now stand beside the old well.""",
    ],
    "B": [
        "Write a long, original scene in which a retired cartographer hears a strange sound at a neighbourhood potluck. Let dialogue carry the story.",
        "Describe a fictional city where all the clocks run at slightly different speeds. Follow a young chef through a busy morning in at least three paragraphs.",
        "Compose a reflective essay about why particular smells can remind us of forgotten friendships. Include an original anecdote from a train journey.",
    ],
}
