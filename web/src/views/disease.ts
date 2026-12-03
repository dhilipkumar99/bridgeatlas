import { external, geneLink, h, replace } from "../dom";
import { loadGene, loadIndex, loadMeta, type GeneIndex, type GenePayload, type GeneRow, type Meta } from "../data";
import { datatypeLabel, disease, type DiseaseInfo } from "../api";
import { computePanel } from "../components/compute";
import { async, failure, loading, panel, scoreBar } from "../components/panel";

const SET_SIZE = 50;

export async function diseaseView(root: HTMLElement, efoId: string): Promise<void> {
  replace(root, loading("Loading disease"));
  let d: DiseaseInfo | null;
  let index: GeneIndex, meta: Meta;
  try {
    [d, index, meta] = await Promise.all([disease(efoId), loadIndex(), loadMeta()]);
  } catch (e) {
    return replace(root, failure(e));
  }
  if (!d) return replace(root, h("div", { class: "empty" }, h("h1", null, "Unknown disease ID ", efoId)));
  document.title = `${d.name} · BridgeAtlas`;

  const inModel = (ens: string, sym: string) => index.byEnsembl.get(ens) ?? index.bySymbol.get(sym.toUpperCase()) ?? null;
  const modeled = d.associatedTargets.rows
    .map((r) => ({ r, row: inModel(r.target.id, r.target.approvedSymbol) }))
    .filter((x): x is { r: typeof x.r; row: GeneRow } => x.row != null)
    .slice(0, SET_SIZE);

  replace(root,
    h("header", { class: "entity" },
      h("div", { class: "eyebrow" }, "Disease", h("span", { class: "chip" }, d.id)),
      h("h1", null, d.name),
      d.description ? h("p", { class: "summary" }, d.description) : null,
      d.therapeuticAreas.length ? h("p", { class: "muted" }, "Therapeutic areas: ", d.therapeuticAreas.map((a) => a.name).join(", ")) : null,
      h("nav", { class: "outlinks" }, external(`https://platform.opentargets.org/disease/${d.id}`, "Open Targets"))),
    h("div", { class: "section" },
      h("h2", { class: "section-title" }, "What is known", h("span", { class: "muted" }, " · curated, live from Open Targets")),
      h("div", { class: "panel-grid" }, targetsPanel(d, index))),
    h("div", { class: "section" },
      h("h2", { class: "section-title" }, "What the model adds", h("span", { class: "muted" }, " · NASA BridgeRNA, precomputed")),
      modeled.length < 5
        ? h("p", { class: "muted" }, "Too few associated genes are in the model vocabulary for a model view.")
        : h("div", { class: "panel-grid" },
          async(Promise.all(modeled.map((m) => loadGene(m.row.idx))),
            (payloads) => modelPanel(modeled.map((m) => m.row), payloads, index, meta), "Loading model neighborhoods"),
          computePanel({
            title: "Run in-silico masking of the associated genes", label: d.name, meta, index,
            genes: modeled.map((m) => m.row.symbol), sizes: [10, 20, 30, 50],
            about: h("div", null,
              h("p", null, "Masks each of the top associated genes (by Open Targets score) in one tissue you choose and records how the model’s predictions for every other gene shift. Runs on a free Google Colab GPU; the result appears here when done."),
              h("p", null, h("strong", null, "Combined shift"), " ranks genes outside the set that the whole set moves most: candidate downstream readouts of the disease genes in that tissue’s expression context. ",
                h("strong", null, "Links within the set"), " show which disease genes the model uses to predict each other."),
              h("p", null, "These are statements about the model’s learned conditional structure, not knockdown experiments or causal claims.")),
          }),
        )));
}

function targetsPanel(d: DiseaseInfo, index: GeneIndex): HTMLElement {
  let limit = 25;
  const body = h("div");
  const draw = () => replace(body,
    h("table", { class: "data" },
      h("thead", null, h("tr", null, h("th", null, "#"), h("th", null, "Gene"), h("th", null, "Name"), h("th", null, "Score"), h("th", null, "Evidence"))),
      h("tbody", null, d.associatedTargets.rows.slice(0, limit).map((r, i) => {
        const modeled = index.byEnsembl.has(r.target.id) || index.bySymbol.has(r.target.approvedSymbol.toUpperCase());
        return h("tr", null,
          h("td", { class: "muted" }, String(i + 1)),
          h("td", null, geneLink(r.target.approvedSymbol), modeled ? null : h("span", { class: "chip warn", title: "Not in BridgeRNA vocabulary" }, "not modeled")),
          h("td", { class: "name" }, r.target.approvedName),
          h("td", null, scoreBar(r.score)),
          h("td", null, h("span", { class: "dts" }, [...r.datatypeScores].sort((a, b) => b.score - a.score).slice(0, 3)
            .map((x) => h("span", { class: "chip dt" }, datatypeLabel(x.id))))));
      }))),
    h("div", { class: "row-actions" },
      limit < d.associatedTargets.rows.length
        ? h("button", { type: "button", class: "link-btn", onclick: () => { limit = d.associatedTargets.rows.length; draw(); } }, `Show top ${d.associatedTargets.rows.length}`)
        : null,
      h("span", { class: "muted small" }, `${d.associatedTargets.count.toLocaleString()} associated targets in total.`)));
  draw();
  return panel({ title: "Associated genes", provenance: "curated", source: "Open Targets Platform", body,
    about: "Ranked by the Open Targets overall association score (0–1), which integrates genetic, somatic, drug, pathway, expression, animal-model and literature evidence." });
}

/**
 * Model view of the disease's top associated genes:
 *  1. cohesion: are these genes model-neighbors of each other more than chance?
 *  2. modules: connected groups among them
 *  3. candidates: genes outside the set that sit in many members' neighborhoods
 */
function modelPanel(set: GeneRow[], payloads: GenePayload[], index: GeneIndex, meta: Meta): HTMLElement {
  const threshold = meta.neighbors.null.quantiles["0.999"];
  const members = new Set(set.map((r) => r.idx));
  const G = meta.num_genes;

  let observed = 0, expected = 0;
  const adj = new Map<number, Set<number>>(set.map((r) => [r.idx, new Set()]));
  const hits = new Map<number, { count: number; sum: number; via: number[] }>();
  for (const p of payloads) {
    const strong = p.nb.filter(([, c]) => c >= threshold);
    expected += strong.length * (members.size - 1) / (G - 1);
    for (const [j, c] of strong) {
      if (members.has(j)) {
        observed++;
        adj.get(p.i)!.add(j); adj.get(j)!.add(p.i);
      } else {
        const e = hits.get(j) ?? { count: 0, sum: 0, via: [] };
        e.count++; e.sum += c; e.via.push(p.i);
        hits.set(j, e);
      }
    }
  }

  // connected components of the undirected neighbor graph among members
  const seen = new Set<number>();
  const modules: number[][] = [];
  for (const r of set) {
    if (seen.has(r.idx) || !adj.get(r.idx)!.size) continue;
    const comp: number[] = [];
    const stack = [r.idx];
    seen.add(r.idx);
    while (stack.length) {
      const v = stack.pop()!;
      comp.push(v);
      for (const w of adj.get(v)!) if (!seen.has(w)) { seen.add(w); stack.push(w); }
    }
    modules.push(comp);
  }
  modules.sort((a, b) => b.length - a.length);

  const candidates = [...hits.entries()].filter(([, e]) => e.count >= 2)
    .sort((a, b) => b[1].count - a[1].count || b[1].sum - a[1].sum).slice(0, 20);
  const fold = expected > 0 ? observed / expected : 0;
  const sym = (i: number) => index.rows[i].symbol;

  return panel({
    title: "Model neighborhood of the top associated genes",
    provenance: "model",
    source: `top ${set.length} modeled genes`,
    about: h("div", null,
      h("p", null, `Takes the ${set.length} highest-scoring associated genes that BridgeRNA models and looks at their model-implied neighbors (moderate or stronger, cosine ≥ ${threshold.toFixed(3)}).`),
      h("p", null, "Cohesion compares how often these genes are each other’s neighbors with what random gene sets would give. Modules are groups linked through neighbor relations. Candidates are genes outside the set that appear in several members’ neighborhoods."),
      h("p", null, h("strong", null, "Candidates are hypotheses for follow-up, not disease associations."), " They reflect shared expression context in the model, which can come from shared cell type or tissue as much as shared mechanism.")),
    body: h("div", null,
      h("p", { class: "kpi" },
        h("strong", null, `${observed}`), " neighbor links among these genes vs ", h("strong", null, expected.toFixed(1)), " expected by chance",
        expected > 0 ? [" (", h("strong", null, `${fold.toFixed(1)}×`), ")"] : null,
        h("span", { class: "muted" }, fold >= 3 ? " — the model sees much of this gene set as one expression program." :
          fold >= 1.5 ? " — moderate shared expression structure." : " — little shared expression structure; the associations are likely mechanistically diverse.")),
      modules.length
        ? h("div", null, h("h3", null, "Modules among associated genes"),
          h("ul", { class: "modules" }, modules.slice(0, 8).map((m) =>
            h("li", null, h("span", { class: "muted" }, `${m.length} genes: `), m.map((i, k) => [k ? ", " : "", geneLink(sym(i))])))))
        : null,
      h("h3", null, "Model-implied candidates"),
      candidates.length
        ? h("table", { class: "data" },
          h("thead", null, h("tr", null, h("th", null, "Gene"), h("th", null, "Name"), h("th", { class: "num" }, "Members linked"), h("th", null, "Neighbor of"))),
          h("tbody", null, candidates.map(([j, e]) => h("tr", null,
            h("td", null, geneLink(sym(j))),
            h("td", { class: "name" }, index.rows[j].name),
            h("td", { class: "num" }, String(e.count)),
            h("td", { class: "small" }, e.via.slice(0, 6).map((i, k) => [k ? ", " : "", geneLink(sym(i))]), e.via.length > 6 ? ` +${e.via.length - 6}` : "")))))
        : h("p", { class: "muted" }, "No gene outside the set is a neighbor of two or more members.")),
  });
}
