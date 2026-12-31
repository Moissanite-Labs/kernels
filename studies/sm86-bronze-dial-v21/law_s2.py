"""Law S2: the sm_86 load/store queue of one warp, in exact integer eighths of a cycle.

Read from the binary: stall counts, scoreboard barriers, wait masks, wait_group literals. Mechanism:
  1. LDGSTS.128 and LDS.128 leave one queue in program order, so a load waits behind every earlier copy request.
  2. Copy requests leave `gap` apart and land `lat` later. Loads leave `occ` apart, the result is ready `occ + lds` after that.
  3. A load takes the shared-memory port for `pd` cycles. Copies then in flight land later by that much; idle time in the
     return stream absorbs the delay. Copies requested later are not affected.
  4. S2+w only: in a quiet run (loads issued while every requested copy is already retired by a wait) each load after the
     fourth occupies the port `w` cycles longer. Four loads are one tile, so w acts only when a full drain sinks two or more.
theta = (occ, lds, lat, gap, pd, w).
"""
from common import U, need


def law_s2(tape, theta, quiet=None):
    occ, lds, lat, gap, pd, w = theta
    t = head = gfree = lfree = land = 0
    rel, sent, fin, groups = [0] * 8, [], [], []
    done = retired = run = 0
    for c, stall, wb, rb, mask, k in tape:
        if mask:
            for b in range(6):
                if mask >> b & 1 and rel[b] > t:
                    t = rel[b]
        if c == 'Q':
            j = len(groups) - k
            if j > retired:
                for f in fin[done:groups[j - 1]]:
                    if f > land:
                        land = f
                done = groups[j - 1]
                if land > t:
                    t = land
                retired = j
        elif c == 'G':
            s = max(t, gfree, head)
            gfree, head, run = s + gap, s, 0
            sent.append(s)
            fin.append(s + lat)
            if s > rel[rb]:
                rel[rb] = s
        elif c == 'S':
            s = max(t, lfree, head)
            run = run + 1 if done == len(fin) else 0
            if quiet is not None:
                quiet.append(run)
            hold = occ + w if run > 4 else occ
            lfree, head = s + hold, s
            if s + hold + lds > rel[wb]:
                rel[wb] = s + hold + lds
            push, prev = pd, s
            for i in range(done, len(fin)):
                if push <= 0:
                    break
                f = fin[i]
                if f > s and sent[i] <= s:
                    push -= max(0, f - prev - gap)
                    prev = f
                    if push > 0:
                        fin[i] = f + push
        elif c == 'C':
            groups.append(len(fin))
        elif c == 'E':
            return t
        t += max(stall, 1) * U
    need(False, 'no end clock')
