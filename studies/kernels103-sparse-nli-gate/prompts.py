"""Frozen before inspecting the held-out syntax banks. No exemplars.

These are the exact four clause-local questions used by the sparse
entailment gate. Each question is asked only about one closed clause and
one proposed (subject, relation, object) triple. The gate runs a question
only when the pointer proposes a write with a nonnegative write-versus-null
margin; reads and missing proposals bypass the gate entirely.
"""

AXES = ("assert", "revoke", "negate", "irrealis")

QUESTIONS = (
    "Does the author directly affirm that {y} is now {x}'s {r}? Count factual updates. Exclude denials, removals, speculation, reported speech and vague mentions.",
    "Does the author explicitly say that {y}'s role as {x}'s {r} has ended through removal or departure? A new appointment or a simple denial does not count.",
    "Does the author directly deny that {y} is {x}'s {r}? Count explicit exclusions, never and no longer.",
    "Is the idea that {y} is {x}'s {r} merely hypothetical, attributed to others, uncertain or left open by the author?",
)

PROMPTS = tuple(
    "<|im_start|>system\nUse only the given sentence. Answer Yes or No.<|im_end|>\n"
    "<|im_start|>user\nSentence: {clause}\n" + q + "<|im_end|>\n<|im_start|>assistant\n"
    for q in QUESTIONS
)

ANSWERS = [
    [prefix + v for prefix in ("", " ") for v in (w, w.lower(), w.upper())]
    for w in ("Yes", "No")
]
