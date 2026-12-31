"""Rebuild from installed public sources with system CPython 3.14.8. No downloads."""

import ast
import bisect
import collections
import graphlib
import heapq
import json
import statistics
import textwrap
from pathlib import Path

DEST = Path(__file__).parent
LIB = Path("/usr/lib/python3.14")
ATEN = (
    Path.home()
    / ".venvs/aletheia-gpu/lib/python3.12/site-packages/torch/include/ATen/native/cuda"
)
tasks = []


def add(regime, slug, sources, prompt, answer):
    tasks.append(
        dict(regime=regime, name=slug, sources=sources, prompt=prompt, reference=answer)
    )


def excerpt(spec, doc=False):
    mod, name = spec.split(".")
    path = mod + ".py"
    if mod == "collections":
        path = "collections/__init__.py"
    code = (LIB / path).read_text()
    node = next(
        n
        for n in ast.walk(ast.parse(code))
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    url = f"https://github.com/python/cpython/blob/v3.14.8/Lib/{path}#L{node.lineno}-L{node.end_lineno}"
    return url, ast.get_docstring(node) if doc else ast.get_source_segment(code, node)


def edit(spec, request, replacements):
    src, code = excerpt(spec)
    out = code
    for old, new in replacements:
        if old not in out:
            raise ValueError(old)
        out = out.replace(old, new)
    add(
        "code",
        spec,
        [src],
        request
        + " Keep unrelated lines and comments. Return only the complete replacement function.\n\n"
        + code,
        out,
    )


edit(
    "heapq._siftup",
    "Adapt this min-heap routine for the max heap. Use the existing _siftdown_max helper and keep the tie rule.",
    [
        ("_siftup(", "_siftup_max("),
        ("smaller", "larger"),
        ("heap[childpos] < heap[rightpos]", "heap[rightpos] < heap[childpos]"),
        ("_siftdown(", "_siftdown_max("),
    ],
)
edit(
    "bisect.bisect_right",
    "Create bisect_right_checked. Reject hi beyond the end of the sequence with IndexError before entering either loop.",
    [
        ("def bisect_right(", "def bisect_right_checked("),
        (
            "hi = len(a)",
            'hi = len(a)\n    elif hi > len(a):\n        raise IndexError("hi exceeds sequence length")',
        ),
    ],
)
edit(
    "textwrap.indent",
    "Extract a sibling function named indent_all. By default prefix even blank lines. Leave custom predicates intact and update the docstring.",
    [
        ("def indent(", "def indent_all("),
        (
            "all non-empty lines that do not\n    consist solely of whitespace characters",
            "every line",
        ),
        (
            "        # str.splitlines(keepends=True) doesn't produce the empty string,\n        # so we need to use `str.isspace()` rather than a truth test.\n",
            "",
        ),
        (
            "            if not line.isspace():\n                prefixed_lines.append(prefix)",
            "            prefixed_lines.append(prefix)",
        ),
    ],
)
edit(
    "statistics.fmean",
    "Add a keyword-only empty=None fallback for empty unweighted inputs. Only return it when it is supplied and non-None, coercing it to float. Document the change.",
    [
        ("weights=None)", "weights=None, *, empty=None)"),
        (
            "it raises a StatisticsError.",
            "it raises a StatisticsError unless empty is set.",
        ),
        (
            "if not n:\n",
            "if not n:\n            if empty is not None:\n                return float(empty)\n",
        ),
    ],
)
edit(
    "textwrap.dedent",
    "Rename this function strip_margin and make its two extrema descriptive. Use first and last instead of l1 and l2. Avoid changing output or errors.",
    [("dedent(", "strip_margin("), ("l1", "first"), ("l2", "last")],
)
code = (
    (ATEN / "im2col.cuh")
    .read_text()
    .split("// CUDA_NUM_THREADS = 1024")[1]
    .split("\ntemplate <typename dt>\nvoid im2col(")[0]
    .strip()
)
add(
    "code",
    "im2col-padding",
    [
        "https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/cuda/im2col.cuh"
    ],
    "The image pipeline needs nonzero padding. Rename this CUDA kernel im2col_pad_kernel and pass const dt pad_value immediately before data_col. Preserve indexing and return the complete kernel only.\n\n"
    + code,
    code.replace("im2col_kernel", "im2col_pad_kernel")
    .replace("dt* data_col", "const dt pad_value,\n    dt* data_col")
    .replace("static_cast<dt>(0)", "pad_value"),
)


def docs(specs):
    sources, parts = [], []
    for spec in specs.split():
        url, body = excerpt(spec, True)
        sources.append(url)
        parts.append(spec + "\n" + body)
    return sources, "\n\n".join(parts)


def rag(slug, specs, question, answer):
    sources, context = docs(specs)
    add("rag", slug, sources, context + "\n\nUse both excerpts. " + question, answer)


rag(
    "merge-insert",
    "heapq.merge bisect.insort_right",
    "An event log is merged from sorted partitions, then a late event is inserted in a materialized index. Explain ordering, storage and ties to a reviewer.",
    "Use heapq.merge for the partitions. It returns a generator and assumes that each of the input streams is already sorted (smallest to largest). This avoids pulling the entire log into memory. Once a sorted list has been materialized, bisect.insort_right can insert the late event. If the event key already occurs, the new entry goes to the right of the rightmost equal entry. Use the same key function for both operations.",
)
rag(
    "scheduling",
    "graphlib.get_ready graphlib.static_order",
    "Explain when to use the incremental scheduler versus a single iterator for a build. Include dependencies and failure conditions.",
    "Use get_ready when workers can finish at different times. Call prepare first or get_ready raises ValueError. Initially it returns all nodes with no predecessors. As workers finish, mark those nodes with done so that further calls can return newly unblocked work. An empty tuple means there is no ready work at that instant. For a serial build, static_order returns an iterable of nodes in a topological order and manages preparation and completion itself. A cycle raises CycleError.",
)
rag(
    "numeric-types",
    "statistics.mean statistics.fmean",
    "Which API would you use for exact accounting inputs versus a fast float dashboard? Explain output and empty input behavior.",
    "For accounting data use mean. The examples show that Fraction inputs produce a Fraction and Decimal inputs retain decimal arithmetic. For the dashboard, fmean converts the data to floats and computes the arithmetic mean. It runs faster than the mean() function and it always returns a float. Both calls need an empty-input policy because both raise StatisticsError when the dataset is empty.",
)
rag(
    "email-format",
    "textwrap.dedent textwrap.indent",
    "Describe how to quote an indented block of email. What happens with mixed tabs and spaces or whitespace-only lines?",
    "First use dedent to remove common leading whitespace from every line. Tabs and spaces are both treated as whitespace, but they are not equal, so a tab and two spaces do not establish a shared margin. Entirely blank lines are normalized to a newline character. Then use indent with the quotation prefix. The default selects non-empty lines that do not consist solely of whitespace characters. Supply a predicate that always returns true if blank lines should carry the prefix as well.",
)
rag(
    "diff-service",
    "difflib.unified_diff difflib.context_diff",
    "Write a short review note comparing output conventions for a service that receives lines without newlines. Mention context size and labels.",
    "Both interfaces compare two sequences of lines and return a generator of delta lines. The default amount of context is three lines and can be changed with n. Use fromfile and tofile to identify the inputs. A unified diff combines changes in a compact hunk, while a context diff separates the old and new views. For inputs that do not have trailing newlines, set the lineterm argument to the empty string so the control lines follow the same convention.",
)
rag(
    "bounded-ranking",
    "heapq.nsmallest heapq.nlargest",
    "Explain how an on-call engineer can report the three shortest and three longest jobs by elapsed time. Include both sorted equivalents and discuss streams.",
    "Use nsmallest(3, jobs, key=elapsed) for the shortest jobs. The sorted equivalent is sorted(jobs, key=elapsed)[:3]. For the longest jobs use nlargest(3, jobs, key=elapsed), equivalent to sorted(jobs, key=elapsed, reverse=True)[:3]. Both APIs take a key function to extract a comparison key from each element. If jobs is a single-use iterator, retain the records or arrange a second traversal before making the second call.",
)


def trace(slug, specs, question, records):
    sources, context = docs(specs)
    lines = [json.dumps(row, ensure_ascii=False) for row in records]
    add(
        "structured",
        slug,
        sources,
        context
        + "\n\n"
        + question
        + " Continue this audit log after the two supplied records. Return only the remaining JSON Lines, in order.\n"
        + "\n".join(lines[:2]),
        "\n".join(lines[2:]),
    )


data = [36, 18, 27, 18, 41, 8, 32, 27, 19, 15]
stack = []
rows = []
for x in data:
    lo, hi = bisect.bisect_left(stack, x), bisect.bisect_right(stack, x)
    bisect.insort_right(stack, x)
    rows.append(
        dict(latency_ms=x, left_rank=lo, right_rank=hi, ordered_ms=stack.copy())
    )
trace(
    "percentile-inserts",
    "bisect.bisect_left bisect.bisect_right",
    "Starting empty, find both insertion ranks before each right insert for these latency observations "
    + str(data)
    + ".",
    rows,
)
rows = []
h = []
for x in data:
    heapq.heappush(h, x)
    rows.append(
        dict(
            enqueued=x, next_job=h[0], queue_length=len(h), urgent=heapq.nsmallest(3, h)
        )
    )
trace(
    "urgent-queue",
    "heapq.heappush heapq.nsmallest",
    "Enqueue priorities "
    + str(data)
    + " into an empty min heap. Report the next priority and up to three smallest after each push.",
    rows,
)
rows = []
q = collections.deque(maxlen=4)
for x in data:
    q.append(x)
    rows.append(
        dict(
            reading=x,
            window=list(q),
            mean=statistics.fmean(q),
            median=statistics.median(q),
        )
    )
trace(
    "rolling-sensor",
    "statistics.fmean statistics.median",
    "For sensor readings "
    + str(data)
    + " keep the last four including the current one. Report each trailing mean and median.",
    rows,
)
graph = {
    "schema": [],
    "assets": [],
    "models": ["schema"],
    "views": ["models", "assets"],
    "routes": ["views"],
    "docs": ["routes"],
    "package": ["docs"],
    "smoke": ["package"],
    "publish": ["smoke"],
}
g = graphlib.TopologicalSorter(graph)
g.prepare()
rows = []
while g.is_active():
    ready = sorted(g.get_ready())
    g.done(*ready)
    rows.append(
        dict(
            stage=len(rows) + 1,
            completed=ready,
            workers=len(ready),
            active_after=g.is_active(),
        )
    )
trace(
    "build-stages",
    "graphlib.get_ready graphlib.is_active",
    "Process a batch of all ready nodes each round, sorted alphabetically. Mark that batch done before checking activity. Dependencies are "
    + json.dumps(graph)
    + ".",
    rows,
)
lines = [
    "BIN 3",
    "   ticket",
    "  ",
    "oversized carton",
    "   two rolls",
    " fragile",
    "   ",
    "end of list",
    "returns",
]
rows = [
    dict(line=i + 1, raw=s, quoted=textwrap.indent(s, "> "), chars=len(s))
    for i, s in enumerate(lines)
]
trace(
    "warehouse-labels",
    "textwrap.indent",
    'Prefix each label with "> " using default selection. Count raw characters including spaces. Input '
    + json.dumps(lines)
    + ".",
    rows,
)
rows = []
for i in range(2, len(data) + 1):
    x = data[:i]
    center = statistics.mean(x)
    rows.append(
        dict(
            samples=i,
            sum_ms=sum(x),
            sum_squares=sum(v * v for v in x),
            range_ms=max(x) - min(x),
            twice_cross_terms=sum(x) ** 2 - sum(v * v for v in x),
        )
    )
trace(
    "moment-expansion",
    "statistics.mean statistics.variance",
    "For every prefix length 2 through 10 of "
    + str(data)
    + ", expand the square of its sum. Twice the cross terms equals that square minus the sum of squares. Include the range.",
    rows,
)

cold = [
    (
        "ferry",
        "Write a short literary scene from a ferry mechanic’s point of view. A passenger brings a bowl of snow aboard in July. Leave the cause unexplained.",
        "Her palms had gone scarlet where they cupped the enamel. I offered a rag from my pocket, black with engine grease, and she accepted it as gravely as a medal. Outside, sun blistered the paint on our railings. We could hear children diving from the pier. Halfway across she asked whether I had ever been to Prague. By then a single pine needle floated in clear water.",
    ),
    (
        "radio",
        "Compose an opening paragraph for a coastal radio play. Let an ordinary sound interrupt a difficult apology. Avoid explaining the backstory.",
        "Mara drew breath. Somewhere downstairs a teaspoon fell into a sink and spun for an astonishing length of time. “You kept my room,” she said eventually. A gull walked along the skylight, webbed feet bright orange against that pale morning sky. Father shifted his weight from one slipper to the other. “Well,” he began, and reached for another cup.",
    ),
    (
        "city",
        "Imagine a city that rents out shadows. Follow one customer through an awkward transaction in fewer than ninety words.",
        "At closing time the clerk laid three long silhouettes across a velvet counter. Two wore hats. Basil chose the third because its shoulders seemed capable of bearing disappointment. Payment went smoothly until he tried to leave. His purchase clung to a brass umbrella stand, trembling whenever traffic passed outside. Behind him somebody coughed. Would he consider exchanging it for something smaller, perhaps a bird?",
    ),
    (
        "orchard",
        "Draft a museum label narrated by a retired orchard keeper about a peculiar pair of pruning shears. Use sensory detail and understated humor.",
        "Pear sap dries amber in that little groove beside the hinge. You can still smell it on damp mornings. My brother filed those teeth himself after a winter spent arguing with an apricot tree. Look closely at the handle. Five notches record successful grafts, while a rather deeper cut commemorates an unsuccessful negotiation with his thumb. We bought our fruit that autumn.",
    ),
    (
        "planet",
        "Begin a field diary on an unfamiliar moon where weather travels underground. Suggest danger through a small domestic detail.",
        "Breakfast tasted faintly metallic today. Beneath my bunk a low pressure front moved east, rattling pebbles against the foundations. Our survey flags stood perfectly still outside. I washed up slowly, watching pale rings drift across the dishwater despite a steady hand. When I opened the cupboard every glass had turned upside down. Nobody mentioned sending for a relief crew.",
    ),
    (
        "theatre",
        "Give a costume designer a brief monologue about the night an understudy changed the ending of a comedy. Convey admiration without praise.",
        "I had sewn sixteen mother-of-pearl buttons onto that ridiculous waistcoat. During his final speech he unfastened each one with exquisite care, pausing twice to consult an imaginary timetable. Normally we would hear laughter before the curtain fell. Instead four hundred people sat quietly until he folded his clothes over a chair and walked barefoot into the painted sea. Even our prompter forgot to breathe.",
    ),
]
for slug, prompt, answer in cold:
    add("cold", slug, [], prompt, answer)
(DEST / "real_workloads.json").write_text(
    json.dumps(tasks, indent=2, ensure_ascii=False) + "\n"
)
