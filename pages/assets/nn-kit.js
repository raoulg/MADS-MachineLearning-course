/* Diagram kit. A student writes <nn-flow> with the parts inside it; this file draws them.

   <nn-flow [fragment] [shape="B × 256"]>   a left-to-right chain of parts
   <nn-in [shape=".."]>label                a tensor entering or leaving the chain
   <nn-block kind="mix|state|plain" out=".." [sub=".."]>label
   <nn-bar>label                            leaves the shape alone
   <nn-skip [out=".."]>..parts..            input goes round the parts and is added back
   <nn-join op="+|×|‖" [out=".."] [label=".."]>[<nn-side out=".." [kind] [sub]>label</nn-side>]
   <nn-opt name="..">..parts..              a dashed frame: the search may leave it out
   <nn-loop times="3" [note=".."] [out=".."]>..parts..   a solid frame drawn once
   <nn-parallel [n="8"] [op="+|×|‖"] [top="2"] [show="8"] [out=".."] [label=".."]>
                                            parts side by side on the same input, each on a lane
     <nn-lane>..parts..</nn-lane>           one per lane, where the lanes differ; or
     ..parts..                              written once, what each of the n lanes runs
     <nn-side out="B × 8">router</nn-side>  a weight per lane, into a Σ that sums the lanes
   gained="+4.3" by="idea-name"             a measured number on a block, bar or side stream

   An arrow carries the shape after the part before it. A block or ‖ join without `out`
   leaves the shape unknown and the next arrow reads "shape?". The arrow after a bar is
   bare, because the arrow before the bar already carries the shape. A fragment is a
   chain drawn open at both ends, with bare arrows in and out. A block without a valid
   `kind`, and anything that is not a part, is drawn as an orange "?" part.

   Parts that run side by side on the same input are lanes, never a loop: parallel
   kernels, the heads of attention, the experts of a mixture. `op` says how the lanes
   become one (+ unless given); with a router as side stream they meet in a Σ that weighs
   them. Up to `show` lanes (8 unless given) are all drawn; with more, the first two and
   the last stand for the rest, with ⋯ and the number between them.

   A chain wider than its column continues on a new row, marked ↵ and ↳. A frame wider
   than its column lays its parts out in rows of its own inside the frame. */
(() => {
  'use strict';

  const TAGS = ['in', 'block', 'bar', 'skip', 'join', 'opt', 'loop', 'side', 'parallel', 'lane'];
  // Pages written with the first names of the parallel parts still draw.
  const ALIASES = { experts: 'parallel', expert: 'lane' };
  const LANES_SHOWN = 8;
  const KINDS = ['mix', 'state', 'plain'];
  const BREAK_RESERVE = 44;
  const CONTINUE_WIDTH = 64;
  const AFTER_WIDTH = 110;
  const FRAME_INSET = 24;
  const ARROW_WIDTH = 36;
  const MIN_ZOOM = 0.6;
  const SKIP_PAD = 20;
  const SKIP_STEP = 14;

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const squash = (s) => s.replace(/\s+/g, ' ').trim();
  const total = (u) => u.pre + u.html + u.after;
  const unit = (html, extra) => Object.assign({ pre: '', html, after: '' }, extra);

  /* ---- reading the written parts into plain objects ---- */

  function isPart(el) {
    return [...TAGS, ...Object.keys(ALIASES)].some((t) => el.localName === 'nn-' + t);
  }

  // Parts, plus an "unknown" node for any other element or loose text.
  function readKids(el, owner) {
    const kids = [];
    el.childNodes.forEach((child) => {
      if (child.nodeType === 1 && isPart(child)) {
        kids.push(read(child));
      } else if (child.nodeType === 1) {
        console.warn(`nn-kit: <${child.localName}> inside <${owner}> is not a part of the kit`);
        kids.push({ tag: 'unknown', text: child.localName, kids: [] });
      } else if (child.nodeType === 3 && squash(child.textContent)) {
        console.warn(`nn-kit: loose text "${squash(child.textContent)}" inside <${owner}> is not a part of the kit`);
        kids.push({ tag: 'unknown', text: squash(child.textContent), kids: [] });
      }
    });
    return kids;
  }

  function read(el) {
    const bare = el.localName.replace(/^nn-/, '');
    const tag = ALIASES[bare] || bare;
    const attr = (name) => (el.hasAttribute(name) ? el.getAttribute(name) : undefined);
    const rawKind = attr('kind');
    const node = {
      tag,
      text: '',
      kids: [],
      kind: KINDS.includes(rawKind) ? rawKind : tag === 'side' && rawKind === undefined ? 'mix' : 'nokind',
      out: attr('out'),
      shape: attr('shape'),
      sub: attr('sub'),
      op: attr('op') || (tag === 'parallel' ? undefined : '+'),
      label: attr('label'),
      name: attr('name'),
      times: attr('times'),
      n: attr('n'),
      top: attr('top'),
      show: attr('show'),
      note: attr('note'),
      gained: attr('gained'),
      by: attr('by'),
    };
    if (['skip', 'opt', 'loop', 'join', 'parallel', 'lane'].includes(tag)) {
      node.kids = readKids(el, el.localName);
    } else {
      node.text = squash(el.textContent);
    }
    return node;
  }

  /* ---- drawing ---- */

  // shape: a string labels the arrow, undefined leaves it bare, null says "shape?".
  function arrow(shape, o = {}) {
    if (shape === undefined || shape === '') {
      const style = o.minw ? ` style="min-width:${o.minw}px"` : '';
      return `<span class="nn-t stub"${style}><span></span></span>`;
    }
    if (shape === null) return '<span class="nn-t noshape"><span>shape?</span></span>';
    const cls = (o.minw ? ' wide' : '') + (o.pad ? ' pad' : '');
    const style = o.minw ? ` style="min-width:${o.minw}px"` : '';
    return `<span class="nn-t${cls}"${style}><span>${esc(shape)}</span></span>`;
  }

  function badge(node) {
    if (node.gained === undefined) return '';
    const by = node.by ? `measured by the idea ${node.by}` : 'measured';
    return `<span class="nn-impact" title="${esc(by)}">${esc(node.gained)}</span>`;
  }

  const sideOf = (node) => (node && node.tag === 'join' ? node.kids.find((k) => k.tag === 'side') : undefined);

  // Estimated width of a side stream's block in monospace text.
  function sideWidth(join) {
    const s = sideOf(join);
    if (!s) return 0;
    return Math.max(s.text.length * 7.6, (s.sub || '').length * 6.4) + 19;
  }

  // Minimum width of the arrow between two parts, so a side stream hanging over the
  // join after it, and one over the join before it, do not touch.
  function arrowOptions(cur, next) {
    const pad = cur.gained !== undefined;
    if (!sideOf(next)) return { pad };
    const apart = sideOf(cur) ? (sideWidth(cur) + sideWidth(next)) / 2 - 24 : 0;
    return { pad, minw: Math.round(Math.max(104, apart)) };
  }

  function side(node, cls = 'nn-side') {
    const shape = node.out === undefined
      ? '<span class="nn-tv noshape"><span>shape?</span></span>'
      : `<span class="nn-tv"><span>${esc(node.out)}</span></span>`;
    const sub = node.sub ? `<small>${esc(node.sub)}</small>` : '';
    return `<span class="${cls}">${block(node, sub)}${shape}</span>`;
  }

  function block(node, sub) {
    const q = node.kind === 'nokind' ? '<small class="nn-q">kind?</small>' : '';
    return `<span class="nn-b ${node.kind}">${esc(node.text)}${q}${sub || ''}${badge(node)}</span>`;
  }

  // How many skips sit inside this node's parts.
  function skipHeight(node) {
    return node.kids.reduce((h, k) => Math.max(h, skipHeight(k) + (k.tag === 'skip' ? 1 : 0)), 0);
  }
  const skipPad = (node) => SKIP_PAD + SKIP_STEP * skipHeight(node);

  // Draws one part as a unit and moves state.cur (the shape the next arrow carries)
  // and state.bare (the part just drawn was a bar) forward.
  function part(node, state) {
    switch (node.tag) {
      case 'in':
        state.cur = node.shape === undefined ? null : node.shape;
        state.bare = false;
        return unit(`<span class="nn-b io">${esc(node.text)}</span>`);
      case 'block': {
        state.cur = node.out === undefined ? null : node.out;
        state.bare = false;
        return unit(block(node, node.sub ? `<small>${esc(node.sub)}</small>` : ''));
      }
      case 'bar':
        state.bare = true;
        return unit(`<span class="nn-bar">${esc(node.text)}${badge(node)}</span>`);
      case 'join': {
        const keepsShape = node.op === '+' || node.op === '×';
        if (node.out !== undefined) state.cur = node.out;
        else if (!keepsShape) state.cur = null;
        state.bare = false;
        const cap = node.label ? `<span class="nn-cap">${esc(node.label)}</span>` : '';
        const sides = node.kids.filter((k) => k.tag === 'side').map((k) => side(k)).join('');
        return unit(`<span class="nn-b join">${esc(node.op)}${cap}${sides}</span>`);
      }
      case 'skip':
        return skip(node, state);
      case 'loop':
      case 'opt':
        return frame(node, state);
      case 'parallel':
        return parallel(node, state);
      default:
        return unit(`<span class="nn-b nokind">?<small class="nn-q">${esc(node.text)}</small></span>`);
    }
  }

  // The parts as units, each with the arrow after it except the last, so a row can
  // break between two of them.
  function chain(nodes, state) {
    return nodes.map((node, i) => {
      const u = part(node, state);
      if (i < nodes.length - 1) {
        u.after = arrow(state.bare ? undefined : state.cur, arrowOptions(node, nodes[i + 1]));
      }
      return u;
    });
  }

  function skip(node, state) {
    const input = state.cur;
    const inner = { cur: state.cur, bare: false };
    const body = chain(node.kids, inner).map(total).join('');
    const last = !node.kids.length || inner.bare ? undefined : inner.cur;
    state.cur = node.out !== undefined ? node.out : inner.cur === null || inner.cur === undefined ? input : inner.cur;
    state.bare = false;
    return unit(`<span class="nn-skip" style="--p:${skipPad(node)}px">${arrow(undefined)}${body}${node.kids.length ? arrow(last) : ''}<span class="nn-b join">+</span></span>`);
  }

  function frameHtml(f, inner, wrapped) {
    const cls = `nn-frame${f.loop ? ' loop' : ''}${f.skipFirst ? ' skipfirst' : ''}${wrapped ? ' wrapped' : ''}`;
    return `<span class="${cls}" style="--p:${f.pad}px"><span class="nn-tab">${esc(f.title)}</span>${inner}</span>`;
  }

  function frame(node, state) {
    const inner = { cur: state.cur, bare: false };
    const kids = chain(node.kids, inner);
    const first = node.kids[0];
    const skipFirst = !!first && first.tag === 'skip';
    const f = {
      loop: node.tag === 'loop',
      skipFirst,
      pad: skipFirst ? skipPad(first) : SKIP_PAD,
      title: node.tag === 'loop'
        ? `loop × ${node.times || '?'}${node.note ? ' · ' + node.note : ''}`
        : `opt${node.name ? ' · ' + node.name : ''}`,
      kids,
    };
    state.cur = node.out !== undefined ? node.out : inner.cur;
    state.bare = false;
    const opens = skipFirst ? '' : arrow(undefined);
    return unit(frameHtml(f, opens + kids.map(total).join('') + arrow(undefined)), { frame: f });
  }

  // What each lane runs: the parts written once stand for every lane, an <nn-lane> for one.
  function laneChains(node) {
    const own = node.kids.filter((k) => k.tag === 'lane');
    if (own.length) return own.map((k) => k.kids);
    const shared = node.kids.filter((k) => k.tag !== 'side');
    const n = Number(node.n);
    return Array.from({ length: Number.isInteger(n) && n > 0 ? n : 1 }, () => shared);
  }

  const routerOf = (node) => node.kids.find((k) => k.tag === 'side');

  // How the lanes become one: the op given, else a Σ when a router weighs them, else +.
  const meetOf = (node) => node.op || (routerOf(node) ? 'Σ' : '+');

  // Parts side by side: the input reaches every lane, each lane runs its parts, and the
  // lanes meet in one join; a router coming in from the side weighs them.
  function parallel(node, state) {
    const chains = laneChains(node);
    const count = node.n || String(chains.length);
    const show = Math.max(3, Number(node.show) || LANES_SHOWN);
    const input = state.cur;
    let last = { cur: input, bare: false };
    const lane = (kids, i) => {
      last = { cur: input, bare: false };
      const body = chain(kids, last).map(total).join('');
      return `<span class="nn-lane"><small class="nn-nr">${i + 1}</small>${arrow(undefined)}${body}<span class="nn-rest"></span></span>`;
    };
    const drawn = chains.length <= show
      ? chains.map(lane)
      : [lane(chains[0], 0), lane(chains[1], 1),
        `<span class="nn-lane more"><span class="nn-more">⋯</span><small>${esc(count)} lanes</small></span>`,
        lane(chains[chains.length - 1], chains.length - 1)];
    const given = last.cur === null || last.cur === undefined || last.bare ? undefined : last.cur;
    const meet = meetOf(node);
    state.cur = node.out !== undefined ? node.out : meet === '‖' ? null : last.cur;
    state.bare = false;
    const router = routerOf(node);
    const text = node.label || (node.top ? `top ${node.top} of ${count}` : '');
    const cap = text ? `<span class="nn-cap">${esc(text)}</span>` : '';
    const weights = router ? side(router, drawn.length < 3 ? 'nn-side' : 'nn-side nn-router') : '';
    const join = `<span class="nn-b join">${esc(meet)}${cap}${weights}</span>`;
    return unit(`<span class="nn-parallel"><span class="nn-lanes">${drawn.join('')}</span>${arrow(given, { minw: 104 })}${join}</span>`);
  }

  const gainText = (n) => (n.gained !== undefined ? `${n.gained}${n.by ? ' ' + n.by : ''}` : '');

  function gains(nodes) {
    return nodes.flatMap((n) => [n.gained !== undefined ? n : null, ...gains(n.kids)]).filter(Boolean);
  }

  function describe(nodes) {
    return nodes.map((n) => {
      const shape = n.tag === 'in' ? n.shape : n.out;
      const gain = n.gained !== undefined ? `, gained ${n.gained}${n.by ? ' by ' + n.by : ''}` : '';
      const sub = n.sub ? `, ${n.sub}` : '';
      let head;
      let inner = '';
      if (n.tag === 'join') {
        head = `join ${n.op}${n.label ? ' (' + n.label + ')' : ''}`;
        inner = n.kids.filter((k) => k.tag === 'side').map((s) => ` with side stream ${s.text}${s.sub ? ', ' + s.sub : ''}${s.out ? ' of shape ' + s.out : ''}${s.gained !== undefined ? ', gained ' + s.gained + (s.by ? ' by ' + s.by : '') : ''}`).join('');
      } else if (n.tag === 'loop') {
        head = `loop × ${n.times || '?'}${n.note ? ' (' + n.note + ')' : ''}`;
        inner = ` (${describe(n.kids)})`;
      } else if (n.tag === 'opt') {
        head = `opt ${n.name || ''}`;
        inner = ` (${describe(n.kids)})`;
      } else if (n.tag === 'skip') {
        head = 'skip';
        inner = ` (${describe(n.kids)})`;
      } else if (n.tag === 'parallel') {
        const chains = laneChains(n);
        const router = routerOf(n);
        const own = n.kids.some((k) => k.tag === 'lane');
        head = `${n.n || chains.length} lanes side by side${n.top ? ', the top ' + n.top + ' kept' : ''}`;
        const lanes = own
          ? chains.map((c, i) => `lane ${i + 1}: ${describe(c)}`).join('; ')
          : `each: ${describe(chains[0])}`;
        const meet = router ? `summed with the weights of ${router.text}` : `joined by ${meetOf(n)}`;
        inner = ` (${lanes}), ${meet}`;
      } else {
        head = n.text;
      }
      return head + (n.tag === 'join' ? '' : sub) + inner + (shape ? ` → ${shape}` : '') + gain;
    }).join(', ');
  }

  /* ---- the element ---- */

  class NnFlow extends HTMLElement {
    connectedCallback() {
      if (this._started) return;
      this._started = true;
      if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', () => this.build(), { once: true });
      } else {
        this.build();
      }
    }

    build() {
      this.source = dedent(this.innerHTML);
      this.model = readKids(this, 'nn-flow');
      const state = { cur: this.getAttribute('shape') || undefined, bare: false };
      this.units = chain(this.model, state);
      if (this.hasAttribute('fragment') && this.units.length) {
        // Room for a side stream that hangs over the first join, wider than the join.
        const room = sideOf(this.model[0]) ? { minw: Math.round(sideWidth(this.model[0]) / 2 - 24) } : {};
        this.units[0].pre = arrow(this.getAttribute('shape') || undefined, room);
        this.units[this.units.length - 1].after += arrow(undefined);
      }
      const measured = gains(this.model).map(gainText);
      this.gainsLine = measured.length
        ? `<p class="nn-gains">measured: ${measured.map(esc).join(' · ')}</p>`
        : '';
      this.setAttribute('role', 'img');
      this.setAttribute('aria-label', describe(this.model));
      this.layout();
      this.setAttribute('data-ready', '');
      if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => this.layout());
      let width = this.clientWidth;
      new ResizeObserver(() => {
        if (this.clientWidth !== width) {
          width = this.clientWidth;
          this.layout();
        }
      }).observe(this);
    }

    layout() {
      if (!this.units.length) {
        this.innerHTML = '';
        return;
      }
      const available = this.clientWidth;
      if (!available) {
        if (!this.querySelector('.nn-row')) this.innerHTML = `<div class="nn-row">${this.units.map(total).join('')}</div>`;
        return;
      }
      this.innerHTML = this.drawRows(this.units, available, false) + this.gainsLine;
      this.fit();
    }

    // A row holding a part wider than the row (a skip that cannot be broken) is shrunk
    // to fit, down to a floor; inner rows first, so the outer ones measure what is left.
    fit() {
      Array.from(this.querySelectorAll('.nn-row')).reverse().forEach((row) => {
        const content = row.firstElementChild;
        if (row.scrollWidth <= row.clientWidth + 1) return;
        content.style.zoom = Math.max(MIN_ZOOM, row.clientWidth / content.scrollWidth);
      });
    }

    // Widths of the units laid out in one unbroken row.
    measure(units) {
      const probe = document.createElement('div');
      probe.className = 'nn-row nn-probe';
      probe.innerHTML = units.map((u) => `<span class="nn-u">${total(u)}</span>`).join('');
      this.appendChild(probe);
      const cells = Array.from(probe.children);
      const lefts = cells.map((c) => c.getBoundingClientRect().left);
      const widths = cells.map((c, i) => (i + 1 < cells.length ? lefts[i + 1] - lefts[i] : c.getBoundingClientRect().width + 8));
      probe.remove();
      return widths;
    }

    // Fills rows greedily. A frame wider than a whole row gets a row of its own.
    drawRows(units, available, inner) {
      const widths = this.measure(units);
      const rows = [];
      let row = [];
      let used = 0;
      let carry = 0;
      const flush = () => {
        if (row.length) rows.push({ idx: row });
        row = [];
      };
      units.forEach((u, i) => {
        const w = widths[i];
        if (u.frame && w > available) {
          flush();
          rows.push({ wrap: i });
          carry = AFTER_WIDTH;
          return;
        }
        const reserve = i < units.length - 1 ? BREAK_RESERVE : 0;
        if (row.length && used + w + reserve > available) flush();
        if (!row.length) {
          used = rows.length ? CONTINUE_WIDTH + carry : 0;
          carry = 0;
        }
        row.push(i);
        used += w;
      });
      flush();

      return rows.map((r, ri) => {
        if (r.wrap !== undefined) return this.drawFrameRow(units, r.wrap, available, inner, ri === rows.length - 1);
        const prev = ri > 0 ? rows[ri - 1] : null;
        const open = ri > 0
          ? `<span class="nn-b io">↳</span>${prev.wrap !== undefined ? units[prev.wrap].after || arrow(undefined) : arrow(undefined)}`
          : '';
        const close = ri < rows.length - 1 ? '<span class="nn-b io">↵</span>' : '';
        return rowHtml(open + r.idx.map((i) => total(units[i])).join('') + close, inner, '');
      }).join('');
    }

    drawFrameRow(units, index, available, inner, isLast) {
      const u = units[index];
      const f = u.frame;
      const kids = f.kids.map((k) => ({ ...k }));
      if (kids.length) {
        if (!f.skipFirst) kids[0].pre = arrow(undefined) + kids[0].pre;
        kids[kids.length - 1].after += arrow(undefined);
      }
      const around = (u.pre ? ARROW_WIDTH : 0) + (isLast && u.after ? ARROW_WIDTH : 0);
      const body = `<span class="nn-inner">${this.drawRows(kids, available - FRAME_INSET - around, true)}</span>`;
      return rowHtml(u.pre + frameHtml(f, body, true) + (isLast ? u.after : ''), inner, ' framerow');
    }
  }

  function rowHtml(body, inner, extra) {
    const tall = body.includes('class="nn-side"');
    const pads = Array.from(body.matchAll(/--p:(\d+)px/g), (m) => Number(m[1]));
    const base = tall ? (inner ? 82 : 104) : inner ? 28 : 34;
    const top = Math.max(base, ...pads);
    const cap = body.includes('nn-cap') ? ' cap' : '';
    return `<div class="nn-row${cap}${extra}" style="padding-top:${top}px"><div class="nn-fit">${body}</div></div>`;
  }

  function dedent(html) {
    const lines = html.replace(/^\n+|\s+$/g, '').split('\n');
    const indent = Math.min(...lines.filter((l) => l.trim()).map((l) => l.match(/^ */)[0].length));
    return lines.map((l) => l.slice(indent)).join('\n');
  }

  [...TAGS, ...Object.keys(ALIASES)].forEach((t) => {
    if (!customElements.get('nn-' + t)) customElements.define('nn-' + t, class extends HTMLElement {});
  });
  if (!customElements.get('nn-flow')) customElements.define('nn-flow', NnFlow);
})();
