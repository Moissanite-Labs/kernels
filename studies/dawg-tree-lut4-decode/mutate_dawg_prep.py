"""Single-site semantic mutants. Compilation and baseline failures are fatal.

Every test invokes the modified production function. Hash, formatting, source
inspection and timeout failures never qualify as kills.
"""

import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_dawg_prep as test

# Line | exact substring | replacement. Line ids distinguish repeated sites.
CHANGES = """23|len(self.tokens)|len(self.tokens)-1
35|= length|= 0
39|= end|= None
52|extend(token)|extend(0)
58|del states[old].children[child]|pass
59|= parent|= 0
60|states[parent].children[child] = None|pass
63|is not int|is int
66|self.last|0
67|self.size + 1|self.size
67|, self.size)|, self.size+1)
68|p >= 0|p > 0
69|= cur|= 0
70|states[p].link|-1
72|p >= 0|p > 0
74|= q|= 0
75|+ 1 <|+ 1 <=
75|+ 1 <|+ 2 <
77|length + 1|length
78|states[q].edges.copy()|{}
78|.edges.copy()|.edges
80|states[q].link|0
81|self._attach(q, target)|pass
82|p >= 0|p > 0
83|= target|= cur
84|states[p].link|-1
85|cur, target|cur, 0
86|+= 1|+= 2
87|cur, tok_id|cur, 0
88|return cur|return target
93|self.states[u]|self.states[0]
95|return None|return 0
96|return u|return 0
100|self.size|self.size % 2
102|version + 1|version
102|version - 1|version
107|!= version|== version
109|reversed(order)|order
111|int(s.end is not None)|1
112|s.end if count else -1|-1
115|count += n|count += 1
115|count += n|count = n
116|max(last, pos)|min(last, pos)
117|(count, last)|(last, count)
118|= version|= version+1
122|[0]|[1]
125|[1]|[0]
128|endpos_count(v)|endpos_count(u)
128|tok:|v:
134|while u and|if u and
135|self.states[u].link|0
136|self.states[u].length|0
137|self.states[u]|self.states[0]
138|length + 1|length
139|u, length|u, self.states[u].length
150|min_match < 2|min_match < 1
150|max_nodes < 1|max_nodes < 0
150|max_depth < 0|max_depth < -1
150|max_branch < 1|max_branch < 0
153|self.token,|self.last,
153|self.last,|0,
157|context[-1]|context[0]
158|longest_suffix(context)|longest_suffix(context[:-1])
163|states[u].link|0
164|states[u].length|0
165|length < min_match|length <= min_match
166|(-1,)|(0,)
166|((True,),)|((False,),)
169|[root]|[0]
169|[-1]|[0]
169|[0]|[1]
172|>= max_depth|> max_depth
174|matched >= min_match|matched >= min_match + 2
175|states[state].link|0
176|states[state].length|0
177|matched < min_match|matched <= min_match
181|states[state]|states[0]
182|stats(dest)|stats(state)
183|-count,|count,
183|-recent,|recent,
184|+= count|+= 1
185|[:max_branch]|[:1]
185|[:max_branch]|[:max_branch+1]
186|mass * 0.90|1.0
186|0.90|0.10
186|(-neg / total)|1.0
187|-score,|score,
187|, stamp,|, -stamp,
187|token, i,|token, 0,
187|i, dest,|i, state,
187|matched + 1|0
189|offer(0, u,|offer(0, 0,
190|< max_nodes|<= max_nodes
192|append(p)|append(0)
193|append(token)|append(p)
194|depths[p]|depths[-1]
194|+ 1|+ 2
195|< max_nodes|< 2
196|length, -cost|length, cost
199|mask[p]|mask[-1]
199|[False]|[True]
200|row[i] = True|row[i] = False
201|tuple(row)|tuple(reversed(row))
203|depth, depth|depth, tuple(range(len(depth)))
207|max_branch, min_match|max_branch, 2
212|limit < 1|limit < 0
214|= 0,|= 1,
215|tree.tokens[i]|tree.tokens[p]
217|append(u)|append(len(indices))
218|predict(u)|predict(0)
219|append(token)|append(tree.tokens[u])
220|token in eos|False
220|== limit|== 1
222|children.get((u, token))|None
223|tuple(output)|tuple(output[:-1])
223|tuple(indices)|tuple(indices[1:])
227|logits[i]|logits[0]
230|not all|not any
231|not isfinite(max(row))|False
240|row.index(max(row))|row.index(min(row))
240|row.index(max(row))|len(row)-1-row[::-1].index(max(row))
242|eos, limit|(), limit
242|eos, limit|eos, None
247|temperature <= 0|temperature < 0
253|/ temperature|* temperature
253|x - peak|peak - x
257|+= weight|+= 1
258|append(total)|append(weight)
259|rng.random() * total|rng.random()
259|rng.random()|1-rng.random()
261|threshold < end|threshold <= end
262|return j|return 0
265|eos, limit|(), limit
265|eos, limit|eos, None"""


def main():
    source = (test.SRC / "dawg_tree.py").read_text()
    test.core(test.load_candidate(source), short=True)
    rows = []
    signatures = set()
    for change in CHANGES.splitlines():
        line, old, new = change.split("|")
        i = int(line)
        lines = source.splitlines(keepends=True)
        test.need(lines[i - 1].count(old) == 1, change)
        lines[i - 1] = lines[i - 1].replace(old, new)
        code = "".join(lines)
        signature = ast.dump(ast.parse(code))
        test.need(
            signature not in signatures and signature != ast.dump(ast.parse(source)),
            "duplicate mutant",
        )
        signatures.add(signature)
        mutant = test.load_candidate(code)
        suite = (
            test.automata
            if 35 <= i <= 139
            else test.rollouts
            if i >= 210
            else test.drafts
        )
        try:
            suite(mutant, True)
        except test.Failed as error:
            status = "oracle"
            reason = str(error)
        except (IndexError, ValueError, TypeError, KeyError, ArithmeticError) as error:
            status = "runtime"
            reason = type(error).__name__
        else:
            status = "survived"
            reason = ""
        rows.append(
            dict(
                change=change,
                sha256=sha256(code.encode()).hexdigest(),
                suite=suite.__name__,
                status=status,
                reason=reason,
            )
        )
    counts = Counter(r["status"] for r in rows)
    print(
        json.dumps(
            dict(
                total=len(rows),
                killed=len(rows) - counts["survived"],
                survivors=counts["survived"],
                counts=counts,
                mutations=rows,
            ),
            indent=2,
        )
    )
    test.need(len(rows) >= 80 and not counts["survived"], "mutation gate")


if __name__ == "__main__":
    main()
