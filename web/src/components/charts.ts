import { fmt, geneLink, h, replace, s } from "../dom";
import type { GeneIndex, Pair } from "../data";

// ---------------------------------------------------------------- tooltip

let tip: HTMLDivElement | null = null;
function tooltip(): HTMLDivElement {
  if (!tip) {
    tip = h("div", { class: "tooltip", role: "tooltip", hidden: true });
    document.body.appendChild(tip);
  }
  return tip;
}
function showTip(e: MouseEvent, content: Node) {
  const t = tooltip();
  t.replaceChildren(content);
  t.hidden = false;
  const pad = 12;
  const { innerWidth: W } = window;
  const r = t.getBoundingClientRect();
  t.style.left = `${Math.min(e.clientX + pad, W - r.width - pad)}px`;
  t.style.top = `${e.clientY + pad}px`;
}
const hideTip = () => { if (tip) tip.hidden = true; };

// ------------------------------------------------- tissue dumbbell (dot) plot

export interface TissueDatum { name: string; obs: number | null; pred: number | null }

/**
 * Observed GTEx median TPM vs the model's prediction for the gene *while it is
 * masked*, per tissue. One axis (TPM, log scale); two series with a legend and
 * direct row labels; hover tooltip; table view.
 */
export function tissueChart(data: TissueDatum[], initialRows = 18): HTMLElement {
  const rows = data.filter((d) => d.obs != null).sort((a, b) => (b.obs! - a.obs!) || a.name.localeCompare(b.name));
  if (!rows.length) return h("p", { class: "muted" }, "This gene is not measured in GTEx v8, so there is no tissue profile.");
  let showAll = false;
  let asTable = false;
  const root = h("div", { class: "tissue-chart" });

  const tx = (v: number) => Math.log10(1 + Math.max(0, v));
  const maxV = Math.max(...rows.flatMap((d) => [d.obs ?? 0, d.pred ?? 0]), 1);
  const maxT = Math.ceil(tx(maxV));
  const ticks = Array.from({ length: maxT + 1 }, (_, i) => Math.pow(10, i) - 1).map((v) => (v === 0 ? 0 : Math.round(v + 1)));

  const draw = () => {
    const shown = showAll ? rows : rows.slice(0, initialRows);
    const labelW = 260, W = 760, plotW = W - labelW - 16, rowH = 18, top = 26;
    const H = top + shown.length * rowH + 8;
    const x = (v: number) => labelW + (tx(v) / maxT) * plotW;

    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img",
      "aria-label": `Observed vs model-predicted expression across ${shown.length} tissues` },
      ticks.map((t) => s("g", { class: "tick" },
        s("line", { x1: x(t), x2: x(t), y1: top - 6, y2: H - 4 }),
        s("text", { x: x(t), y: top - 12, "text-anchor": "middle" }, t >= 1000 ? `${t / 1000}k` : String(t)))),
      shown.map((d, i) => {
        const y = top + i * rowH + rowH / 2;
        const xo = x(d.obs!), xp = d.pred != null ? x(d.pred) : null;
        return s("g", {
          class: "row",
          onmousemove: (e: MouseEvent) => showTip(e, h("div", null,
            h("strong", null, d.name),
            h("div", null, h("span", { class: "sw obs" }), `Observed (GTEx median): ${fmt.num(d.obs)} TPM`),
            h("div", null, h("span", { class: "sw pred" }), `Model, gene masked: ${fmt.num(d.pred)} TPM`),
            d.pred != null && d.obs! > 0 && d.pred > 0
              ? h("div", { class: "muted" }, `ratio ${fmt.num(d.pred / d.obs!)}×`) : null)),
          onmouseleave: hideTip,
        },
        s("rect", { class: "hit", x: 0, y: y - rowH / 2, width: W, height: rowH }),
        s("text", { class: "rlabel", x: labelW - 10, y: y + 4, "text-anchor": "end" }, d.name),
        xp != null ? s("line", { class: "link", x1: Math.min(xo, xp), x2: Math.max(xo, xp), y1: y, y2: y }) : null,
        xp != null ? s("circle", { class: "dot pred", cx: xp, cy: y, r: 4.5 }) : null,
        s("circle", { class: "dot obs", cx: xo, cy: y, r: 4.5 }));
      }));
    const table = h("table", { class: "data" },
      h("thead", null, h("tr", null, h("th", null, "Tissue"), h("th", { class: "num" }, "Observed TPM"), h("th", { class: "num" }, "Model TPM (masked)"))),
      h("tbody", null, shown.map((d) => h("tr", null, h("td", null, d.name), h("td", { class: "num" }, fmt.num(d.obs)), h("td", { class: "num" }, fmt.num(d.pred))))));

    replace(root,
      h("div", { class: "chart-controls" },
        h("div", { class: "legend" },
          h("span", null, h("span", { class: "sw obs" }), "Observed (GTEx v8 median TPM)"),
          h("span", null, h("span", { class: "sw pred" }), "Model prediction with this gene hidden")),
        h("div", { class: "seg" },
          h("button", { type: "button", "aria-pressed": String(!asTable), onclick: () => { asTable = false; draw(); } }, "Chart"),
          h("button", { type: "button", "aria-pressed": String(asTable), onclick: () => { asTable = true; draw(); } }, "Table"))),
      asTable ? table : svg,
      rows.length > initialRows
        ? h("button", { type: "button", class: "link-btn", onclick: () => { showAll = !showAll; draw(); } },
          showAll ? "Show fewer tissues" : `Show all ${rows.length} tissues`)
        : null,
      h("p", { class: "axis-note muted" }, "TPM, log scale. Sorted by observed expression."));
  };
  draw();
  return root;
}

// ---------------------------------------------------------- signed effect list

/** Ranked genes with a diverging bar (blue = raises, red = lowers) plus a signed number. */
export function effectList(pairs: Pair[], index: GeneIndex, opts: { limit?: number; unit?: string } = {}): HTMLElement {
  const limit = opts.limit ?? 15;
  const shown = pairs.slice(0, limit);
  if (!shown.length) return h("p", { class: "muted" }, "No effects above the numerical noise floor.");
  const maxAbs = Math.max(...shown.map(([, v]) => Math.abs(v)));
  return h("ol", { class: "effects" }, shown.map(([j, v]) => {
    const w = (Math.abs(v) / maxAbs) * 50;
    const row = index.rows[j];
    return h("li", null,
      row ? geneLink(row.symbol) : h("span", null, `#${j}`),
      h("span", { class: "dbar", title: `${fmt.signed(v)} ${opts.unit ?? ""}` },
        h("span", { class: `half ${v >= 0 ? "pos" : "neg"}`, style: `width:${w.toFixed(1)}%;${v >= 0 ? "left:50%" : `left:${(50 - w).toFixed(1)}%`}` }),
        h("span", { class: "zero" })),
      h("span", { class: "val" }, fmt.signed(v)));
  }));
}
