/* Diagram kit. A student writes <nn-flow> with the parts inside it; this file draws them.

   <nn-flow [fragment] [shape="B × 256"]>   a left-to-right chain of parts
   <nn-in [shape=".."]>label                a tensor entering or leaving the chain
   <nn-block kind="mix|state|plain" out=".." [sub=".."]>label
   <nn-bar>label                            leaves the shape alone
   <nn-skip [out=".."]>..parts..            input goes round the parts and is added back
   <nn-join op="+|×|‖" [out=".."] [label=".."]>[<nn-side out=".." [kind] [sub]>label</nn-side>]
   <nn-opt name="..">..parts..              a dashed frame: the search may leave it out
   <nn-loop times="3" [note=".."] [out=".."]>..parts..   a solid frame drawn once
   gained="+4.3" by="idea-name"             a measured number on a block, bar or side stream

   An arrow carries the shape after the part before it. A block or ‖ join without `out`
   leaves the shape unknown and the next arrow reads "shape?". The arrow after a bar is
   bare, because the arrow before the bar already carries the shape. A fragment is a
   chain drawn open at both ends, with bare arrows in and out.

   A chain wider than its column continues on a new row; the break is marked ↵ and ↳. */
(() => {
  'use strict';

  const TAGS = ['in', 'block', 'bar', 'skip', 'join', 'opt', 'loop', 'side'];
  const KINDS = ['mix', 'state', 'plain'];
  const BREAK_RESERVE = 44;
  const CONTINUE_WIDTH = 64;

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const squash = (s) => s.replace(/\s+/g, ' ').trim();

  /* ---- reading the written parts into plain objects ---- */

  function read(el) {
    const tag = el.localName.replace(/^nn-/, '');
    const attr = (name) => (el.hasAttribute(name) ? el.getAttribute(name) : undefined);
    const node = {
      tag,
      text: '',
      kids: [],
      kind: KINDS.includes(attr('kind')) ? attr('kind') : tag === 'side' ? 'mix' : 'plain',
      out: attr('out'),
      shape: attr('shape'),
      sub: attr('sub'),
      op: attr('op') || '+',
      label: attr('label'),
      name: attr('name'),
      times: attr('times'),
      note: attr('note'),
      gained: attr('gained'),
      by: attr('by'),
    };
    if (['skip', 'opt', 'loop'].includes(tag)) {
      node.kids = Array.from(el.children).filter(isPart).map(read);
    } else if (tag === 'join') {
      node.kids = Array.from(el.children).filter(isPart).map(read);
    } else {
      node.text = squash(el.textContent);
    }
    return node;
  }

  function isPart(el) {
    return TAGS.some((t) => el.localName === 'nn-' + t);
  }

  /* ---- drawing ---- */

  // shape: a string labels the arrow, undefined leaves it bare, null says "shape?".
  function arrow(shape, wide) {
    if (shape === undefined || shape === '') return '<span class="nn-t stub"><span></span></span>';
    if (shape === null) return '<span class="nn-t noshape"><span>shape?</span></span>';
    return `<span class="nn-t${wide ? ' wide' : ''}"><span>${esc(shape)}</span></span>`;
  }

  function badge(node) {
    if (node.gained === undefined) return '';
    const by = node.by ? `measured by the idea ${node.by}` : 'measured';
    return `<span class="nn-impact" title="${esc(by)}" aria-label="${esc(node.gained + ', ' + by)}">${esc(node.gained)}</span>`;
  }

  const hasSide = (node) => node && node.tag === 'join' && node.kids.some((k) => k.tag === 'side');

  function side(node) {
    const shape = node.out === undefined
      ? '<span class="nn-tv noshape"><span>shape?</span></span>'
      : `<span class="nn-tv"><span>${esc(node.out)}</span></span>`;
    const sub = node.sub ? `<small>${esc(node.sub)}</small>` : '';
    return `<span class="nn-side"><span class="nn-b ${node.kind}">${esc(node.text)}${sub}${badge(node)}</span>${shape}</span>`;
  }

  // Draws one part and moves state.cur (the shape the next arrow carries) and
  // state.bare (the part just drawn was a bar) forward.
  function part(node, state) {
    switch (node.tag) {
      case 'in':
        state.cur = node.shape === undefined ? null : node.shape;
        state.bare = false;
        return `<span class="nn-b io">${esc(node.text)}</span>`;
      case 'block': {
        state.cur = node.out === undefined ? null : node.out;
        state.bare = false;
        const sub = node.sub ? `<small>${esc(node.sub)}</small>` : '';
        return `<span class="nn-b ${node.kind}">${esc(node.text)}${sub}${badge(node)}</span>`;
      }
      case 'bar':
        state.bare = true;
        return `<span class="nn-bar">${esc(node.text)}${badge(node)}</span>`;
      case 'join': {
        const keepsShape = node.op === '+' || node.op === '×';
        if (node.out !== undefined) state.cur = node.out;
        else if (!keepsShape) state.cur = null;
        state.bare = false;
        const cap = node.label ? `<span class="nn-cap">${esc(node.label)}</span>` : '';
        return `<span class="nn-b join">${esc(node.op)}${cap}${node.kids.filter((k) => k.tag === 'side').map(side).join('')}</span>`;
      }
      case 'skip':
        return skip(node, state);
      case 'loop':
      case 'opt':
        return frame(node, state);
      default:
        return '';
    }
  }

  // Parts joined by arrows. Returns one string per part, each with the arrow after it
  // (except the last), so the caller can break a row between two of them.
  function chain(nodes, state) {
    return nodes.map((node, i) => {
      const html = part(node, state);
      if (i === nodes.length - 1) return html;
      return html + arrow(state.bare ? undefined : state.cur, hasSide(nodes[i + 1]));
    });
  }

  function skip(node, state) {
    const input = state.cur;
    const inner = { cur: state.cur, bare: false };
    const body = chain(node.kids, inner).join('');
    const last = node.kids.length ? (inner.bare || inner.cur === null ? undefined : inner.cur) : undefined;
    state.cur = node.out !== undefined ? node.out : inner.cur === null || inner.cur === undefined ? input : inner.cur;
    state.bare = false;
    return `<span class="nn-skip">${arrow(undefined)}${body}${node.kids.length ? arrow(last) : ''}<span class="nn-b join">+</span></span>`;
  }

  function frame(node, state) {
    const inner = { cur: state.cur, bare: false };
    const body = chain(node.kids, inner).join('');
    const title = node.tag === 'loop'
      ? `loop × ${node.times || '?'}${node.note ? ' · ' + node.note : ''}`
      : `opt${node.name ? ' · ' + node.name : ''}`;
    const skipFirst = node.kids[0] && node.kids[0].tag === 'skip';
    const opens = skipFirst ? '' : arrow(undefined);
    state.cur = node.out !== undefined ? node.out : inner.cur;
    state.bare = false;
    return `<span class="nn-frame${node.tag === 'loop' ? ' loop' : ''}${skipFirst ? ' skipfirst' : ''}"><span class="nn-tab">${esc(title)}</span>${opens}${body}${arrow(undefined)}</span>`;
  }

  function describe(nodes) {
    return nodes.map((n) => {
      const inner = n.kids.length && n.tag !== 'join' ? ` (${describe(n.kids)})` : '';
      const shape = n.tag === 'in' ? n.shape : n.out;
      const gain = n.gained !== undefined ? `, ${n.gained}${n.by ? ' by ' + n.by : ''}` : '';
      const head = n.tag === 'join' ? `join ${n.op}` : n.tag === 'loop' ? `loop × ${n.times || '?'}` : n.tag === 'opt' ? `opt ${n.name || ''}` : n.tag === 'skip' ? 'skip' : n.text;
      return head + inner + (shape ? ` → ${shape}` : '') + gain;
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
      this.model = Array.from(this.children).filter(isPart).map(read);
      const state = { cur: this.getAttribute('shape') || undefined, bare: false };
      this.units = chain(this.model, state);
      if (this.hasAttribute('fragment')) {
        const lead = arrow(this.getAttribute('shape') || undefined);
        this.units[0] = lead + this.units[0];
        this.units[this.units.length - 1] += arrow(undefined);
      }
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

    // Measures every unit in one unbroken row, then fills rows greedily.
    layout() {
      const available = this.clientWidth;
      if (!available || !this.units.length) {
        if (!this.querySelector('.nn-row')) this.innerHTML = `<div class="nn-row">${this.units.join('')}</div>`;
        return;
      }
      this.innerHTML = `<div class="nn-row nn-probe">${this.units.map((u) => `<span class="nn-u">${u}</span>`).join('')}</div>`;
      const probe = this.firstElementChild;
      const cells = Array.from(probe.children);
      const lefts = cells.map((c) => c.getBoundingClientRect().left);
      const widths = cells.map((c, i) => (i + 1 < cells.length ? lefts[i + 1] - lefts[i] : c.getBoundingClientRect().width + 8));

      const rows = [];
      let row = [];
      let used = 0;
      widths.forEach((w, i) => {
        const reserve = i < widths.length - 1 ? BREAK_RESERVE : 0;
        if (row.length && used + w + reserve > available) {
          rows.push(row);
          row = [];
          used = 0;
        }
        if (!row.length && rows.length) used = CONTINUE_WIDTH;
        row.push(i);
        used += w;
      });
      rows.push(row);

      this.innerHTML = rows.map((idx, r) => {
        const body = idx.map((i) => this.units[i]).join('');
        const tall = body.includes('nn-side');
        const open = r > 0 ? `<span class="nn-b io">↳</span>${arrow(undefined)}` : '';
        const close = r < rows.length - 1 ? '<span class="nn-b io">↵</span>' : '';
        return `<div class="nn-row${tall ? ' tall' : ''}">${open}${body}${close}</div>`;
      }).join('');
    }
  }

  function dedent(html) {
    const lines = html.replace(/^\n+|\s+$/g, '').split('\n');
    const indent = Math.min(...lines.filter((l) => l.trim()).map((l) => l.match(/^ */)[0].length));
    return lines.map((l) => l.slice(indent)).join('\n');
  }

  TAGS.forEach((t) => {
    if (!customElements.get('nn-' + t)) customElements.define('nn-' + t, class extends HTMLElement {});
  });
  if (!customElements.get('nn-flow')) customElements.define('nn-flow', NnFlow);
})();
