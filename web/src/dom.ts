// Minimal hyperscript. No framework: every view is a function returning a node.

type Child = Node | string | number | null | undefined | false | Child[];
type Attrs = Record<string, unknown> & { class?: string; style?: string };

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K, attrs: Attrs | null = null, ...children: Child[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k.startsWith("on") && typeof v === "function") {
        el.addEventListener(k.slice(2).toLowerCase(), v as EventListener);
      } else if (k === "dataset" && typeof v === "object") {
        Object.assign(el.dataset, v);
      } else {
        el.setAttribute(k, v === true ? "" : String(v));
      }
    }
  }
  append(el, children);
  return el;
}

const SVG_NS = "http://www.w3.org/2000/svg";
export function s(tag: string, attrs: Record<string, unknown> = {}, ...children: Child[]): SVGElement {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v as EventListener);
    else el.setAttribute(k, String(v));
  }
  append(el, children);
  return el;
}

function append(el: Node, children: Child[]): void {
  for (const c of children) {
    if (c == null || c === false) continue;
    if (Array.isArray(c)) append(el, c);
    else el.appendChild(typeof c === "object" ? c : document.createTextNode(String(c)));
  }
}

export function replace(el: Element, ...children: Child[]): void {
  el.replaceChildren();
  append(el, children);
}

export const fmt = {
  num(x: number | null | undefined, digits = 2): string {
    if (x == null || !Number.isFinite(x)) return "–";
    if (x === 0) return "0";
    const a = Math.abs(x);
    if (a >= 1000) return x.toLocaleString(undefined, { maximumFractionDigits: 0 });
    if (a >= 10) return x.toFixed(1);
    if (a >= 0.01) return x.toFixed(digits);
    return x.toExponential(1);
  },
  signed(x: number): string {
    return (x > 0 ? "+" : x < 0 ? "−" : "") + fmt.num(Math.abs(x), 3);
  },
};

export function geneLink(symbol: string, extra?: Child): HTMLAnchorElement {
  return h("a", { href: `#/gene/${encodeURIComponent(symbol)}`, class: "gene" }, symbol, extra);
}

export function external(href: string, label: Child): HTMLAnchorElement {
  return h("a", { href, target: "_blank", rel: "noopener noreferrer", class: "ext" }, label);
}
