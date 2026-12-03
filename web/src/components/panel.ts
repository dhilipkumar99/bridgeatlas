import { h } from "../dom";
import { morph } from "./morph";

export type Provenance = "model" | "curated";

/**
 * Every panel declares where its content comes from. Model-derived and curated
 * evidence are visually distinct so nobody mistakes a model output for a
 * database fact.
 */
export function panel(opts: {
  title: string;
  provenance: Provenance;
  source: string;
  about?: Node | string;
  body: Node;
  id?: string;
}): HTMLElement {
  const about = opts.about
    ? h("details", { class: "about" }, h("summary", null, "How to read this"), h("div", null, opts.about))
    : null;
  const header = h("header", null,
    h("h2", null, opts.title),
    h("span", { class: `badge ${opts.provenance}`, title: opts.source },
      opts.provenance === "model" ? "Model-derived" : "Curated", h("span", { class: "src" }, ` · ${opts.source}`)));
  const card = h("section", { class: `panel ${opts.provenance}`, id: opts.id }, header);
  morph(card, header, h("div", null, about, opts.body), opts.title);
  return card;
}

export const loading = (what = "Loading") => h("p", { class: "muted loading", role: "status" }, `${what}…`);

export const failure = (e: unknown) =>
  h("p", { class: "error", role: "alert" }, `Could not load: ${e instanceof Error ? e.message : String(e)}`);

/** Render into a placeholder once a promise settles. */
export function async<T>(p: Promise<T>, render: (v: T) => Node, what?: string): HTMLElement {
  const slot = h("div", { class: "slot" }, loading(what));
  p.then((v) => slot.replaceChildren(render(v)), (e) => slot.replaceChildren(failure(e)));
  return slot;
}

/** Horizontal score bar, 0..1, single-hue sequential. */
export function scoreBar(score: number, label?: string): HTMLElement {
  const pct = Math.max(0, Math.min(1, score)) * 100;
  return h("span", { class: "score", title: label ?? score.toFixed(3) },
    h("span", { class: "track" }, h("span", { class: "fill", style: `width:${pct.toFixed(1)}%` })),
    h("span", { class: "val" }, score.toFixed(2)));
}
