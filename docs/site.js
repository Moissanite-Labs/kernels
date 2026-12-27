/* Page behaviour. The arithmetic is in kernels.js; measured figures below are
 * copied from the receipt file named beside each one. */
{
  const K = window.Kernels;
  const REPO = 'https://github.com/Moissanite-Labs/kernels/';
  const $ = (id) => document.getElementById(id);
  const el = (tag, attrs = {}, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'on') for (const [e, f] of Object.entries(v)) n.addEventListener(e, f);
      else if (k === 'style') n.style.cssText = v;
      else if (v !== false && v != null) n.setAttribute(k, v);
    }
    n.append(...kids.filter((x) => x != null));
    return n;
  };
  const num = (x) => String(x).replace('-', '−');
  const group = (x) => num(x.toLocaleString('en-US'));
  const choose = (box, items, pick, start = 0) => {
    const btns = items.map((t, i) => el('button', { on: { click: () => set(i) } }, t));
    const set = (i) => { btns.forEach((b, j) => b.setAttribute('aria-pressed', i === j)); pick(i); };
    box.append(...btns); set(start);
    return () => btns.forEach((b) => b.setAttribute('aria-pressed', false));
  };

  /* Tooltip: any element given data-tip shows it on hover or focus. */
  const tip = $('tip');
  const showTip = (t) => {
    const r = t.getBoundingClientRect();
    tip.textContent = t.dataset.tip; tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(innerWidth - w - 8, r.left + r.width / 2 - w / 2)) + 'px';
    tip.style.top = (r.top - h - 6 > 60 ? r.top - h - 6 : r.bottom + 6) + 'px';
  };
  for (const e of ['pointerover', 'focusin'])
    document.addEventListener(e, (ev) => {
      const t = ev.target.closest && ev.target.closest('[data-tip]');
      if (t) showTip(t); else tip.hidden = true;
    });
  addEventListener('scroll', () => { tip.hidden = true; }, { passive: true });

  /* ---- Packet and pipeline ------------------------------------------------ */
  const START = [3, -5, 1, 6, -2, 4, 0, -7, 5, 2, -4, 1, -6, 3, 7, -1];
  const INPUT = [12, -7, 25, 3, -18, 9, 14, -2, 6, 21, -11, 8, -5, 17, 2, -13];
  let clean = K.encode(START), nib = clean.slice(), pick = 5;

  const bits = $('bits');
  const columns = nib.map((_, i) => {
    const bar = el('div', { class: 'bar', 'aria-hidden': 'true' }, el('i'), el('span'));
    const cells = [3, 2, 1, 0].map((b) => el('button', {
      class: b ? '' : 'k', tabindex: i || b !== 3 ? -1 : 0, 'data-w': i, 'data-b': b,
      on: { click: () => { nib[i] ^= 1 << b; drawPacket(); } },
    }));
    bits.append(el('div', { class: 'w' }, bar, ...cells));
    return { bar, cells };
  });
  bits.addEventListener('keydown', (e) => {
    const t = e.target, step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!step || !t.dataset.w) return;
    e.preventDefault();
    const next = columns[(+t.dataset.w + step[0] + 16) % 16].cells[(3 - t.dataset.b + step[1] + 4) % 4];
    t.tabIndex = -1; next.tabIndex = 0; next.focus();
  });

  function verdictText(s) {
    const flips = nib.reduce((n, x, i) => n + K.popc(x ^ clean[i]), 0);
    const guarded = nib.reduce((n, x, i) => n + ((x ^ clean[i]) & 1), 0);
    const upper = flips - guarded ? ' Flips in the upper three rows are invisible to this check.' : '';
    if (!flips) return 'Check passed. The packet is intact.';
    if (s.verdict === 'clean') return guarded
      ? `Check passed, wrongly. ${guarded} flips can add up to another valid code.${upper}`
      : 'Check passed, but the packet is damaged. The code only covers the bottom row.';
    if (s.verdict === 'double') return `Damage found, too much to repair. The kernel reports it and leaves the packet alone.${upper}`;
    if (guarded > 1) return `The check points at weight ${s.pos + 1}, but ${guarded} bits were flipped. Three or more can fool it.${upper}`;
    return `One flip found, in weight ${s.pos + 1}. The counts give its position, so it can be flipped back.${upper}`;
  }

  function drawPacket() {
    const small = matchMedia('(max-width:640px)').matches, unit = small ? 38 / 8 : 52 / 8;
    columns.forEach(({ bar, cells }, i) => {
      const v = K.signed4(nib[i]), [fill, label] = bar.children, h = Math.abs(v) * unit * 0.68;
      fill.style.height = h + 'px'; fill.style.top = 8 * unit - (v > 0 ? h : 0) + 'px';
      label.textContent = num(v); label.style.top = 8 * unit + (v < 0 ? h + 4 : -h - 17) + 'px';
      cells.forEach((c, j) => {
        const b = 3 - j, on = (nib[i] >> b) & 1;
        c.textContent = on; c.setAttribute('aria-pressed', !!on);
        c.setAttribute('aria-label', `Weight ${i + 1}, bit ${b}${b ? '' : ', guarded'}`);
        c.classList.toggle('hit', !!(((nib[i] ^ clean[i]) >> b) & 1));
      });
    });
    const { lo, hi } = K.words(nib), s = K.syndrome(lo, hi);
    $('verdict').textContent = verdictText(s);
    $('b-fix').disabled = s.verdict !== 'single';
    drawTrace(lo, hi, s);
  }

  function row(values, cls, press, by) {
    return el('div', { class: 'row16' }, ...values.map((v, i) =>
      el('button', { class: cls(i), 'aria-label': `Weight ${i + 1}: ${v}${by ? `, input ${by[i]}` : ''}`, 'aria-pressed': i === pick,
        on: { click: () => { pick = i; drawPacket(); $('s-' + press).querySelectorAll('button')[i].focus(); } } },
        by ? el('small', {}, '×' + num(by[i])) : null, num(v))));
  }
  const note = (...kids) => el('div', { class: 'note' }, ...kids);
  const bold = (t) => el('b', {}, t);

  function drawTrace(lo, hi, s) {
    const one = (i) => (i === pick ? 'on' : ''), g = pick >> 2;
    const quad = (i) => (i === pick ? 'on' : i >> 2 === g ? 'grp' : '');
    const hex = (x) => x.toString(16).toUpperCase().padStart(8, '0');
    $('s-load').replaceChildren(
      row(nib.map((n) => n.toString(16).toUpperCase()), one, 'load'),
      note('words ', bold('0x' + hex(lo)), ' and ', bold('0x' + hex(hi)), ', lowest digit first above'));

    const lanes = [['all', s.p0, true], ['1s', s.s[0], pick & 1], ['2s', s.s[1], pick & 2],
      ['4s', s.s[2], pick & 4], ['8s', s.s[3], pick & 8]];
    const say = { clean: 'intact', single: `one flip, at weight ${s.pos + 1}`, double: 'two flips, not repairable' }[s.verdict];
    $('s-check').replaceChildren(row(nib.map((n) => n & 1), one, 'check'),
      note(...lanes.map(([n, v, inn]) => el('span', { class: inn ? 'par in' : 'par' }, `${n} `, bold(v))), '→ ', bold(say)),
      note(`Underlined counts include weight ${pick + 1}.`));

    const vals = nib.map(K.signed4), rot = [0, 1, 2, 3].flatMap((k) => K.h4(vals.slice(4 * k, 4 * k + 4)));
    $('s-unpack').replaceChildren(row(vals, one, 'unpack'));
    const [a, b, c, d] = vals.slice(4 * g, 4 * g + 4), sg = [[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]][pick & 3];
    const term = (x, k) => (k > 0 ? ' + ' : ' − ') + (x < 0 ? `(${num(x)})` : x);
    $('s-rotate').replaceChildren(row(rot, quad, 'rotate'),
      note(num(a) + term(b, sg[0]) + term(c, sg[1]) + term(d, sg[2]) + ' = ', bold(num(rot[pick]))));

    const prod = rot.map((r, i) => r * INPUT[i]), sum = (p) => p.reduce((x, y) => x + y, 0);
    $('s-mul').replaceChildren(row(prod, quad, 'mul', INPUT),
      note('this group ', bold(num(sum(prod.slice(4 * g, 4 * g + 4)))), ', whole packet ', bold(num(sum(prod))), ', then × ½ × scale'));
  }

  const flip = (n) => {
    nib = clean.slice();
    const at = [...Array(16).keys()].sort(() => Math.random() - 0.5).slice(0, n);
    at.forEach((i) => { nib[i] ^= 1; });
    drawPacket();
  };
  $('b-one').onclick = () => flip(1);
  $('b-two').onclick = () => flip(2);
  $('b-fix').onclick = () => {
    const { lo, hi } = K.words(nib), s = K.syndrome(lo, hi);
    if (s.verdict === 'single') nib[s.pos] ^= 1;
    drawPacket();
  };
  $('b-new').onclick = () => {
    clean = K.encode(Array.from({ length: 16 }, () => Math.floor(Math.random() * 15) - 7));
    nib = clean.slice(); drawPacket();
  };
  matchMedia('(max-width:640px)').addEventListener('change', drawPacket);
  drawPacket();

  /* ---- Rounding with and without rotation --------------------------------- */
  const BLOCKS = [
    ['Shifted values', [3.4, 2.7, 3.1, 3.8, 2.5, 3.3, 2.9, 3.6, 3.0, 2.6, 3.5, 3.2, 2.8, 3.7, 2.4, 3.1]],
    ['Mixed signs', [1.8, -2.6, 0.7, 3.1, -1.2, -3.4, 2.2, 0.4, -0.9, 1.5, -2.0, 2.9, -0.3, -1.7, 1.1, -1.4]],
    ['One lone spike', [0.12, -0.08, 0.05, -0.15, 0.1, 7.6, -0.06, 0.14, -0.11, 0.09, -0.13, 0.07, 0.04, -0.1, 0.08, -0.05]],
  ];
  const WAYS = [
    ['plain', 'Round directly', '4.5 bits per value'],
    ['rot', 'Rotate, then round', '4.5 bits per value'],
    ['cen', 'Remove the mean, rotate, round', '5.5 bits, to store the mean'],
  ];
  let block = BLOCKS[0][1].slice();
  const TOP = 8, drag = $('drag');
  const handles = block.map((_, i) => {
    const h = el('div', { role: 'slider', tabindex: 0, 'aria-label': `Value ${i + 1}`, 'aria-valuemin': -TOP, 'aria-valuemax': TOP }, el('i'));
    h.addEventListener('keydown', (e) => {
      const d = { ArrowUp: 0.2, ArrowRight: 0.2, ArrowDown: -0.2, ArrowLeft: -0.2 }[e.key];
      if (d) { e.preventDefault(); setValue(i, block[i] + d); }
    });
    drag.append(h); return h;
  });
  const setValue = (i, v) => { block[i] = Math.max(-TOP, Math.min(TOP, Math.round(v * 100) / 100)); unpick(); drawSpread(); };
  const fromPointer = (e) => {
    const r = drag.getBoundingClientRect();
    const i = Math.max(0, Math.min(15, Math.floor((e.clientX - r.left) / r.width * 16)));
    setValue(i, TOP - (e.clientY - r.top) / r.height * 2 * TOP);
  };
  drag.addEventListener('pointerdown', (e) => { drag.setPointerCapture(e.pointerId); fromPointer(e); });
  drag.addEventListener('pointermove', (e) => { if (drag.hasPointerCapture(e.pointerId)) fromPointer(e); });

  const stick = (node, v, max) => {
    const p = Math.min(1, Math.abs(v) / max) * 50;
    node.style.height = p + '%'; node.style.top = (v > 0 ? 50 - p : 50) + '%';
  };
  const wayRows = WAYS.map(([key, name, cost]) => {
    const miss = el('div', { class: 'miss', 'aria-hidden': 'true' }, ...block.map(() => el('div', {}, el('i'))));
    const big = el('div', { class: 'big' }), tag = el('div', { class: 'tag' });
    const box = el('div', { class: 'way' }, el('div', {}, el('h3', {}, name), el('span', { class: 'cap' }, cost)), el('div', {}, big, tag), miss);
    miss.style.gridColumn = '1/-1';
    $('ways').append(box);
    return { key, box, miss, big, tag };
  });
  function drawSpread() {
    handles.forEach((h, i) => { stick(h.firstChild, block[i], TOP); h.setAttribute('aria-valuenow', block[i]); });
    const r = K.threeWays(block);
    const max = Math.max(0.05, ...WAYS.flatMap(([k]) => r[k].map((v, i) => Math.abs(v - block[i]))));
    const best = Math.min(...Object.values(r.err));
    wayRows.forEach(({ key, box, miss, big, tag }) => {
      big.textContent = (r.err[key] * 100).toFixed(1) + '%';
      const win = r.err[key] <= best + 1e-9;
      box.classList.toggle('best', win); tag.textContent = win ? 'smallest error' : 'error';
      [...miss.children].forEach((c, i) => stick(c.firstChild, r[key][i] - block[i], max));
    });
  }
  const unpick = choose($('presets'), BLOCKS.map((b) => b[0]), (i) => { block = BLOCKS[i][1].slice(); drawSpread(); });

  /* joint1b_accuracy.json, rec_rel_l2: [plain, always rotate, better of both] */
  const ARMS = [['Round directly', '--grey'], ['Always rotate', '--orange'], ['Better of the two, per block', '--blue']];
  const REGIMES = [
    ['Two far-off clusters', 0.1088187, 0.01374547, 0.01253297],
    ['Half shifted, half spiky', 0.10237362, 0.05133891, 0.03173025],
    ['Shifted, like model activity', 0.10160193, 0.04705707, 0.04015419],
    ['Routing scores', 0.09722638, 0.05077027, 0.04445915],
    ['Bell curve', 0.09510272, 0.09132385, 0.07712113],
    ['Heavy tails', 0.09260997, 0.09224648, 0.07721255],
    ['Rare large outliers', 0.0910229, 0.09472386, 0.07773352],
    ['One spike per block', 0.07067193, 0.1103823, 0.06586148],
    ['Patterns built to mislead', 0.03899609, 0.08947225, 0.03194617],
  ];
  const pct = (x) => (x * 100).toFixed(1) + '%', AX = 0.12;
  $('dot-legend').append(...ARMS.map(([n, c]) => el('span', { style: `--c:var(${c})` }, n)));
  $('dots').append(...REGIMES.map(([name, ...v]) => el('div', { class: 'dot' }, name,
    el('div', { class: 'track', tabindex: 0, role: 'img', 'aria-label': `${name}: ` + v.map((x, i) => `${ARMS[i][0]} ${pct(x)}`).join(', '),
      'data-tip': v.map((x, i) => `${ARMS[i][0]}: ${pct(x)}`).join('\n') },
    ...v.map((x, i) => el('i', { style: `left:${x / AX * 100}%;background:var(${ARMS[i][1]})` }))))),
  el('div', { class: 'dot axis', 'aria-hidden': 'true' }, el('span'), el('div', { class: 'track' },
    ...[0, 0.04, 0.08, 0.12].map((x) => el('span', { style: `left:${x / AX * 100}%` }, x * 100 + '%')))));
  const table = (head, rows) => el('table', {}, el('thead', {}, el('tr', {}, ...head.map((h, i) => el('th', { class: i ? 'n' : '' }, h)))),
    el('tbody', {}, ...rows.map((r) => el('tr', {}, ...r.map((c, i) => el('td', { class: i ? 'n' : '' }, c))))));
  $('dot-table').append(table(['Test data', ...ARMS.map((a) => a[0])], REGIMES.map(([n, ...v]) => [n, ...v.map(pct)])));

  /* ---- Determinant -------------------------------------------------------- */
  /* dekker_verify.json, fp32_results: sign_flips_fwd, antisym_value_violation_pct */
  const METHODS = [
    ['fma', 'Compiler default', 'one product rounded', 298022, 67.15],
    ['strict', 'Shortcut off', 'both products rounded', 396285, 0],
    ['kahan', 'Kahan’s method', 'tracks one rounding error', 0, 9.17],
    ['twotier', 'Two-step, from this repo', 'tracks both, only when needed', 0, 0],
  ];
  const MATS = [
    ['Nearly equal', [16391, 16390, 16394, 16393], 'The products differ by 3 out of 268 million. A 32-bit float can only step by 32 at that size.'],
    ['Exactly zero', [16391, 32782, 12347, 24694], 'The second column is twice the first, so the answer is zero.'],
    ['Far apart', [30001, 20003, 50021, 70003], 'Every method gets the sign right. Two of them give slightly different sizes when the rows are swapped.'],
    ['Easy', [3, 1, 2, 5], 'Small whole numbers fit exactly, so nothing is rounded.'],
  ];
  const inputs = ['a', 'b', 'c', 'd'].map((k) => $('m-' + k));
  function drawDet() {
    const q = inputs.map((x) => {
      const t = x.value.trim().replace('−', '-'), ok = /^[-+]?\d+$/.test(t) && Math.abs(+t) < 2 ** 24;
      x.setAttribute('aria-invalid', !ok); return ok ? +t : null;
    });
    if (q.includes(null)) { $('det-note').textContent = 'Use whole numbers below 16,777,216.'; return; }
    const sw = [q[2], q[3], q[0], q[1]], ex = K.det.exact(...q);
    $('det-exact').textContent = group(ex + 0); $('det-swap').textContent = group(-ex + 0);
    $('det').replaceChildren(
      el('thead', {}, el('tr', {}, ...['Method', 'Answer', 'Rows swapped', 'Result', 'Wrong signs per million', 'Swap doesn’t mirror']
        .map((h, i) => el('th', { class: i === 1 || i === 2 || i > 3 ? 'n' : '' }, h)))),
      el('tbody', {}, ...METHODS.map(([k, name, how, flips, anti]) => {
        const x = K.det[k](...q), y = K.det[k](...sw);
        const signs = Math.sign(x) === Math.sign(ex) && Math.sign(y) === Math.sign(-ex), mirror = x === -y;
        const [cls, text] = !signs ? ['x', x === 0 && y === 0 ? 'Lost, says zero' : 'Wrong sign']
          : mirror ? ['o', ex ? 'Right sign, mirrors' : 'Right, exactly zero'] : ['x', 'Right sign, doesn’t mirror'];
        return el('tr', {}, el('td', {}, bold(name), el('small', {}, how)),
          el('td', { class: 'n', 'data-l': 'Answer' }, group(x + 0)), el('td', { class: 'n', 'data-l': 'Rows swapped' }, group(y + 0)),
          el('td', {}, el('span', { class: 'v ' + cls }, text)),
          el('td', { class: 'n', 'data-l': 'Wrong signs per million' }, group(flips)),
          el('td', { class: 'n', 'data-l': 'Swap doesn’t mirror' }, anti + '%'));
      })));
  }
  const unpickDet = choose($('det-presets'), MATS.map((m) => m[0]), (i) => {
    MATS[i][1].forEach((v, j) => { inputs[j].value = v; }); drawDet(); $('det-note').textContent = MATS[i][2];
  });
  inputs.forEach((x) => x.addEventListener('input', () => { unpickDet(); $('det-note').textContent = ''; drawDet(); }));

  /* ---- Cache lines: s71 receipt, write_write_8core, ns / total_ops --------- */
  const STRIDES = [[8, 10.672], [16, 6.377], [32, 3.483], [64, 0.629], [128, 0.623]];
  const top = STRIDES[0][1];
  const colNodes = STRIDES.map(([s, ns]) => el('div', { 'data-tip': `${s} bytes apart: ${ns.toFixed(2)} ns per update` },
    ns.toFixed(2), el('i', { style: `height:${ns / top * 86}%` })));
  $('nsbars').append(...colNodes);
  $('nsbars').after(el('div', { class: 'ticks' }, ...STRIDES.map(([s]) => el('span', {}, s + ' B'))));
  choose($('strides'), STRIDES.map(([s]) => s + ' bytes'), (n) => {
    const s = STRIDES[n][0], per = Math.max(1, 64 / s), used = Math.ceil(8 * s / 64);
    colNodes.forEach((c, i) => c.classList.toggle('sel', i === n));
    $('line-cap').textContent = per > 1
      ? `${per === 8 ? 'All eight cores share one line' : per + ' cores share each line'}, so they take turns`
      : s === 64 ? 'Every core has a line to itself' : 'Every core has a line to itself, with a spare between';
    $('mem').replaceChildren(...Array.from({ length: 16 }, (_, r) => el('div', { class: 'ln' + (per > 1 && r < used ? ' clash' : '') },
      ...Array.from({ length: 8 }, (_, c) => {
        const at = (r * 8 + c) * 8, core = at % s === 0 && at / s < 8 ? at / s : null;
        return el('span', { class: core === null ? '' : 'c' }, core === null ? '' : String(core + 1));
      }))));
  });

  /* ---- Spill addresses ----------------------------------------------------- */
  let good = false, at = 4;
  function drawSpill() {
    const steps = K.spillTrace(good), s = steps[at], bad = s.read !== s.want;
    $('a-bad').setAttribute('aria-pressed', !good); $('a-good').setAttribute('aria-pressed', good);
    $('p-prev').disabled = at === 0; $('p-next').disabled = at === steps.length - 1;
    $('reqs').replaceChildren(
      el('thead', {}, el('tr', {}, ...['Request', 'Pass, layer', 'Reads', 'Should read', 'Then writes'].map((h, i) => el('th', { class: i > 1 ? 'n' : '' }, h)))),
      el('tbody', {}, ...steps.map((r, i) => {
        const seen = i <= at;
        return el('tr', { class: i === at ? 'now' : seen ? '' : 'later' }, el('td', {}, String(i + 1)), el('td', {}, r.key.join(', ')),
          el('td', { class: 'n' }, seen ? el('span', { class: r.read === r.want ? '' : 'v x' }, String(r.read)) : '·'),
          el('td', { class: 'n' }, seen ? String(r.want) : '·'), el('td', { class: 'n' }, String(i + 1)));
      })));
    $('slots').replaceChildren(...s.slots.map((c, i) => el('div', { class: i === s.slot ? 'hot' : '' },
      c ? bold(c.value) : bold('–'), c ? `pass ${c.key[0]}, layer ${c.key[1]}` : 'empty')));
    $('store').replaceChildren(...Array.from({ length: good ? 4 : 2 }, (_, a) => el('div', { class: s.evicted && s.evicted.addr === a ? 'hot' : '' },
      bold(s.store[a] ?? '–'), `address ${a}`)));
    const say = $('spill-say'); say.classList.toggle('bad', bad);
    const ev = s.evicted ? `To make room, the value ${s.evicted.value} from pass ${s.evicted.key[0]}, layer ${s.evicted.key[1]} is saved at address ${s.evicted.addr}. ` : '';
    say.textContent = ev + (bad ? `Then this request reads address ${s.addr} and gets ${s.read}. ${s.want ? `Its own value, ${s.want}, was saved there until the other pass overwrote it.` : 'It has never run, so it should start from 0. That value belongs to the other pass.'}`
      : s.read ? `Then this request reads address ${s.addr} and gets ${s.read}, its own earlier value.`
        : s.store[s.addr] === undefined ? 'Nothing is saved for this entry yet, so it starts from 0.' : `Reads ${s.read}.`);
  }
  $('a-bad').onclick = () => { good = false; drawSpill(); };
  $('a-good').onclick = () => { good = true; drawSpill(); };
  $('p-prev').onclick = () => { at--; drawSpill(); };
  $('p-next').onclick = () => { at++; drawSpill(); };
  drawSpill();

  /* ---- Results: s58_qwen25_live_engine_results.json ------------------------ */
  const bars = (id, rows, fmt) => {
    const max = Math.max(...rows.map((r) => r[1]));
    $(id).append(...rows.map(([name, v, us]) => el('div', { class: us ? 'us' : '' }, name,
      el('div', { class: 't' }, el('i', { style: `width:calc((100% - 80px)*${v / max})` }), fmt(v)))));
  };
  bars('tok', [['PyTorch on the GPU, 16-bit', 71.576], ['SiliKernels on the GPU', 400.58, 1],
    ['SiliKernels on the GPU, checking every packet', 388.248, 1], ['SiliKernels on the CPU only', 31.697, 1]], (v) => v.toFixed(0));
  bars('size', [['16-bit', 715.65312], ['Packed, 4.5-bit', 201.27744, 1]], (v) => v.toFixed(0));

  /* ---- Everything in the repository ---------------------------------------- */
  const A = 'NVIDIA Ampere', B = 'NVIDIA Blackwell', C = 'Intel CPU', M = 'Models and proofs';
  const WORK = [
    [[A, C], 'Qwen2.5-0.5B engines', 'cuda/sm86/qwen25_sm86_a16_engine.cu', 'Runs the whole model from packed weights on the GPU, or on the CPU alone when there is no graphics memory to spare.', 'Measured on hardware'],
    [[A], 'Unpacking shootout', 'cuda/sm86/aletheion_sm86_ptx_foundry.cu', 'Ten ways to unpack and multiply 4.5-bit weights. The best reads 647 billion weights per second, as fast as this card’s memory can deliver them.', 'Measured on hardware'],
    [[A], 'Standalone reference kernel', 'cuda/sm86/hf_reference_sm86_a16_blockh4.cu', 'The shortest complete version of the packed-weight multiply. Start here to read code.', 'Built-in self-test'],
    [[A], 'Recurrent model kernels', 'cuda/sm86/holosphere_v3_frontier_sm86.cu', 'Forward and backward steps for HoloSphere, a model that carries a fixed-size state instead of a growing cache.', 'Measured on hardware'],
    [[A], 'Quaternion scans', 'cuda/sm86/su2_holonomy_scan_sm86.cu', 'Twenty-seven kernels that chain 3D-style rotations along a sequence.', 'Compiled and inspected, no timings'],
    [[A], 'Tiny output layer', 'cuda/sm86/README_MONARCH2_FWHT_HEAD.md', 'Replaces a 262 KB byte-prediction table with 17 KB that fits in the GPU’s on-chip memory, at some cost in accuracy.', 'Measured on hardware'],
    [[A], 'Quiet error reporting', 'cuda/sm86/README_SMEM_CANARY_FOLDED_FWHT.md', 'Adds up memory errors on the chip and sends the host one update per group of threads, or none when all is well.', 'Measured on hardware'],
    [[A, C], 'Shared V2 building blocks', 'include/silikernels_v2_contracts.h', 'Common checks, sums and packing shared by the GPU and CPU code.', 'CPU tests, GPU compiled and inspected'],
    [[B], 'Rounding and compiler audit', 'studies/sm120-nvfp4-fwht-sass', 'When rotating a block before 4-bit rounding pays off, and 12,000 cases showing where compiler settings change a sign.', 'Measured on hardware'],
    [[B], 'Per-block choice and safe determinant', 'studies/sm120_joint1b_fouroversix_dekker', 'The two Blackwell kernels shown above, with their full results.', 'Measured on hardware'],
    [[C], 'AVX-512 decoder', 'cpu/avx512/aletheion_avx512_a16_decoder.c', 'Unpacks and multiplies the same format on an Intel laptop, checking for errors as it goes.', 'Measured on hardware'],
    [[C], 'Cache-line benchmark', 'cpu/avx512/s71_proximity_bench.c', 'The spacing experiment above, plus the packed multiply that uses its lesson.', 'Measured on hardware, layout proved in Lean'],
    [[C], 'Model that lives in cache', 'cpu/avx512/README.md', 'A 15-million-weight HoloSphere engine that fits inside the processor’s 24 MB cache. It uses random weights, not a trained model.', 'Measured on hardware'],
    [[C], 'A harder-to-fool rotation', 'had16_avx512_rht', 'A different 16-way mix for the patterns that defeat the usual one.', 'Exact arithmetic checks'],
    [[C], 'Silent overflow guard', 'exact16_freivalds_secded', 'One Intel multiply instruction clips 3.6% of possible inputs without warning. This finds the safe range and enforces it.', 'All 4.3 billion cases counted'],
    [[M], 'Sums that ignore order', 'detreduce_core', 'Adds floating-point numbers so the result is identical however the work is split.', 'Exact arithmetic checks'],
    [[M], 'Matching training and generation', 'qsafe_logbary_tsd', 'Uses those sums so a model scores text the same way when it trains as when it writes.', 'Exact arithmetic checks'],
    [[M], 'Shared spill addresses', 'doorbell_expdec_dda_certs', 'The cache bug above, with a corrected design and its proof.', 'Exhaustive runs, proved in Lean'],
    [[M], 'Routing, queues and sampling', 'studies/exact-berkovich-systolic-boundary', 'Three small decisions where rounding or a short test gives the wrong impression.', 'Exact arithmetic checks'],
    [[M], 'Lean proofs', 'lean', 'Machine-checked facts about cache lines and a 64-byte packet layout.', 'Proved in Lean'],
  ];
  const FILTERS = ['Everything', A, B, C, M];
  choose($('filters'), FILTERS.map((f, i) => `${f} (${i ? WORK.filter((w) => w[0].includes(f)).length : WORK.length})`), (i) => {
    $('work').replaceChildren(...WORK.filter((w) => !i || w[0].includes(FILTERS[i])).map(([hw, name, path, text, proof]) =>
      el('li', {}, el('a', { href: `${REPO}${/\.\w+$/.test(path) ? 'blob' : 'tree'}/main/${path}` }, name),
        el('p', {}, text), el('span', { class: 'm' }, `${hw.join(' and ')}. ${proof}.`))));
  });

  /* ---- Commands ------------------------------------------------------------ */
  const CMDS = [
    ['git clone https://github.com/Moissanite-Labs/kernels && cd kernels', 'Get the code.'],
    ['make verify-readme-figures', 'Compares every figure in the README with the committed benchmark files.'],
    ['make verify-holosphere', 'Checks the HoloSphere compiler reports and hardware records.'],
    ['make test-cpu', 'Tests packing, error repair and overflow guards on your CPU.'],
    ['python3 -I -B studies/sm120_joint1b_fouroversix_dekker/verify/verify_sm120_joint1b_dekker.py --receipts-dir studies/sm120_joint1b_fouroversix_dekker/receipts', 'Replays the Blackwell rounding and determinant examples.'],
  ];
  $('cmds').append(...CMDS.map(([cmd, what]) => {
    const b = el('button', { 'aria-label': 'Copy: ' + what }, 'Copy');
    b.onclick = async () => {
      try { await navigator.clipboard.writeText(cmd); b.textContent = 'Copied'; } catch { b.textContent = 'Select it'; }
      setTimeout(() => { b.textContent = 'Copy'; }, 1500);
    };
    return el('div', {}, el('code', {}, cmd), b, el('p', {}, what));
  }));
}
