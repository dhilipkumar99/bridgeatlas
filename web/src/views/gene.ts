import { external, fmt, geneLink, h, replace } from "../dom";
import {
  loadGene, loadIndex, loadMeta, resolveGene, strength,
  type GeneIndex, type GenePayload, type GeneRow, type Meta,
} from "../data";
import { datatypeLabel, geneSummary, lookupHumanGene, stageLabel, target, type TargetInfo } from "../api";
import { computePanel } from "../components/compute";
import { async, failure, loading, panel, scoreBar } from "../components/panel";
import { effectList, tissueChart } from "../components/charts";

interface Ident { symbol: string; name: string; ensembl: string; entrez: string; aliases: string[] }

export async function geneView(root: HTMLElement, query: string): Promise<void> {
  replace(root, loading("Resolving gene"));
  const [index, meta] = await Promise.all([loadIndex(), loadMeta()]);
  const row = resolveGene(index, query);

  if (row) {
    if (row.symbol !== query) history.replaceState(null, "", `#/gene/${encodeURIComponent(row.symbol)}`);
    document.title = `${row.symbol} · BridgeAtlas`;
    return render(root, row, index, meta, row.symbol.toUpperCase() !== query.toUpperCase() ? query : null);
  }

  // Not a modeled gene: still a useful page from curated sources.
  let hits: Awaited<ReturnType<typeof lookupHumanGene>> = [];
  try { hits = await lookupHumanGene(query); } catch (e) { return replace(root, failure(e)); }
  const exact = hits.find((g) => g.symbol.toUpperCase() === query.toUpperCase()) ?? hits[0];
  if (!exact) {
    document.title = "Gene not found · BridgeAtlas";
    return replace(root, h("div", { class: "empty" },
      h("h1", null, "No human gene matches “", query, "”"),
      h("p", null, "Try an approved symbol (TP53), an alias (p53), an Ensembl ID (ENSG00000141510) or an Entrez ID (7157).")));
  }
  document.title = `${exact.symbol} · BridgeAtlas`;
  return render(root, { ...exact, aliases: [] }, index, meta, null);
}

function render(root: HTMLElement, gene: Ident, index: GeneIndex, meta: Meta, matchedAlias: string | null) {
  const modeled = "idx" in gene ? (gene as GeneRow) : null;
  const payload = modeled ? loadGene(modeled.idx) : null;
  const ot = gene.ensembl ? target(gene.ensembl) : Promise.resolve(null);

  const links = [
    gene.ensembl && external(`https://platform.opentargets.org/target/${gene.ensembl}`, "Open Targets"),
    gene.entrez && external(`https://www.ncbi.nlm.nih.gov/gene/${gene.entrez}`, "NCBI Gene"),
    gene.ensembl && external(`https://www.ensembl.org/Homo_sapiens/Gene/Summary?g=${gene.ensembl}`, "Ensembl"),
    gene.ensembl && external(`https://gtexportal.org/home/gene/${gene.ensembl}`, "GTEx"),
    external(`https://www.ncbi.nlm.nih.gov/clinvar/?term=${encodeURIComponent(gene.symbol)}%5Bgene%5D`, "ClinVar"),
    external(`https://www.genecards.org/cgi-bin/carddisp.pl?gene=${encodeURIComponent(gene.symbol)}`, "GeneCards"),
  ].filter(Boolean) as HTMLElement[];

  const header = h("header", { class: "entity" },
    h("div", { class: "eyebrow" }, "Gene",
      modeled ? h("span", { class: "chip ok" }, "In BridgeRNA vocabulary")
        : h("span", { class: "chip warn" }, "Not in BridgeRNA vocabulary")),
    h("h1", null, gene.symbol, h("span", { class: "subtitle" }, gene.name)),
    matchedAlias ? h("p", { class: "muted" }, `Showing ${gene.symbol}, matched from “${matchedAlias}”.`) : null,
    h("dl", { class: "ids" },
      gene.ensembl ? [h("dt", null, "Ensembl"), h("dd", null, gene.ensembl)] : null,
      gene.entrez ? [h("dt", null, "Entrez"), h("dd", null, gene.entrez)] : null,
      gene.aliases.length ? [h("dt", null, "Also known as"), h("dd", null, gene.aliases.slice(0, 12).join(", "))] : null),
    h("nav", { class: "outlinks", "aria-label": "External resources" }, links),
    gene.entrez ? async(geneSummary(gene.entrez), (sum) => sum
      ? h("p", { class: "summary" }, sum, h("span", { class: "muted" }, " (NCBI Gene summary)"))
      : h("span"), "Loading summary") : null,
  );

  const modelSection = modeled && payload
    ? h("div", { class: "section" },
      h("h2", { class: "section-title" }, "What the model learned", h("span", { class: "muted" }, " · NASA BridgeRNA, precomputed")),
      h("div", { class: "panel-grid" },
      async(payload, (p) => neighborsPanel(p, index, meta, ot), "Loading neighbors"),
      async(payload, (p) => tissuePanel(p, meta), "Loading tissue profile"),
      async(payload, (p) => maskingPanel(p, gene.symbol, index, meta), "Loading masking results"),
      computePanel({
        title: `Run masking of ${gene.symbol} in any tissue`, genes: [gene.symbol], label: gene.symbol, meta, index,
        about: h("div", null,
          h("p", null, "Computes the in-silico masking result above for one tissue you choose, on a free Google Colab GPU, and shows it here when done."),
          h("p", null, "Results are shared: once anyone has run a tissue for this gene, it loads instantly for every visitor.")),
      })))
    : h("div", { class: "section" },
      h("div", { class: "notice" },
        h("strong", null, `${gene.symbol} is not one of the 15,165 genes BridgeRNA models.`),
        " The model's vocabulary is a fixed canonical set; several well-known genes are absent from it. Model-derived panels are unavailable, but curated evidence below still applies."));

  const curatedSection = h("div", { class: "section" },
    h("h2", { class: "section-title" }, "What is known", h("span", { class: "muted" }, " · curated, live from Open Targets")),
    gene.ensembl
      ? h("div", { class: "panel-grid" },
        async(ot, (t) => t ? diseasesPanel(t) : h("p", { class: "muted" }, "Open Targets has no record of this gene."), "Loading disease associations"),
        async(ot, (t) => t ? drugsPanel(t) : h("span"), "Loading drugs"),
        async(ot, (t) => t ? interactionsPanel(t, index) : h("span"), "Loading interactions"),
      )
      : h("p", { class: "muted" }, "No Ensembl ID, so curated lookups are unavailable."));

  replace(root, header, modelSection, curatedSection);
}

// ----------------------------------------------------------------- model panels

function neighborsPanel(p: GenePayload, index: GeneIndex, meta: Meta, ot: Promise<TargetInfo | null>): HTMLElement {
  let limit = 20;
  const body = h("div");
  const partners = new Set<string>();
  const draw = () => {
    const rows = p.nb.slice(0, limit);
    const symbols = p.nb.map(([j]) => index.rows[j]?.symbol).filter(Boolean);
    const gp = `https://biit.cs.ut.ee/gprofiler/gost?organism=hsapiens&query=${encodeURIComponent(
      [index.rows[p.i].symbol, ...symbols.slice(0, 25)].join("\n"))}`;
    replace(body,
      h("table", { class: "data neighbors" },
        h("thead", null, h("tr", null, h("th", null, "#"), h("th", null, "Gene"), h("th", null, "Name"),
          h("th", { class: "num" }, "Cosine"), h("th", null, "Strength"))),
        h("tbody", null, rows.map(([j, c], r) => {
          const g = index.rows[j];
          const st = strength(meta, c);
          return h("tr", { class: st },
            h("td", { class: "muted" }, String(r + 1)),
            h("td", null, geneLink(g.symbol), partners.has(g.symbol) ? h("span", { class: "chip string", title: "Also a STRING interaction partner (Open Targets)" }, "STRING") : null),
            h("td", { class: "name" }, g.name),
            h("td", { class: "num" }, c.toFixed(3)),
            h("td", null, h("span", { class: `chip ${st}` }, st)));
        }))),
      h("div", { class: "row-actions" },
        limit < p.nb.length ? h("button", { type: "button", class: "link-btn", onclick: () => { limit = p.nb.length; draw(); } }, `Show all ${p.nb.length}`) : null,
        h("button", { type: "button", class: "link-btn", onclick: (e: Event) => {
          navigator.clipboard?.writeText(symbols.join("\n"));
          (e.target as HTMLElement).textContent = "Copied";
        } }, "Copy gene list"),
        external(gp, "Enrichment of top 25 in g:Profiler")));
  };
  draw();
  ot.then((t) => {
    for (const r of t?.interactions?.rows ?? []) if (r.targetB) partners.add(r.targetB.approvedSymbol);
    if (partners.size) draw();
  }, () => {});
  const q = meta.neighbors.null.quantiles;
  return panel({
    title: "Model-implied neighbors",
    provenance: "model",
    source: `${meta.neighbors.contexts.length} GTEx tissue contexts`,
    about: h("div", null,
      h("p", null, "For each tissue, every gene was hidden from the model (masked) and its final internal representation was recorded: the model’s picture of that gene inferred from the rest of the transcriptome. Genes with similar pictures across tissues are neighbors."),
      h("p", null, "This is a learned co-expression prior: genes whose levels the model treats as mutually informative. It is ", h("strong", null, "not"), " evidence of physical interaction, regulation or causality."),
      h("p", null, `Strength compares the cosine with random gene pairs: strong ≥ ${q["0.9999"].toFixed(3)} (top 0.01%), moderate ≥ ${q["0.999"].toFixed(3)} (top 0.1%). “STRING” marks neighbors that are also known interaction partners.`)),
    body,
  });
}

function tissuePanel(p: GenePayload, meta: Meta): HTMLElement {
  const data = meta.contexts.map((c, t) => ({ name: c.name, obs: p.tpm[t], pred: p.pred[t] }));
  const paired = data.filter((d) => d.obs != null && d.pred != null && d.obs >= 1);
  const within2 = paired.filter((d) => {
    const r = (d.pred! + 1) / (d.obs! + 1);
    return r >= 0.5 && r <= 2;
  }).length;
  return panel({
    title: "Tissue expression: observed vs model-inferred",
    provenance: "model",
    source: "GTEx v8 median TPM + BridgeRNA",
    about: h("div", null,
      h("p", null, "Blue: the median expression measured by GTEx v8 in each tissue. Orange: what BridgeRNA predicts for this gene when its value is hidden and the model only sees the rest of that tissue’s transcriptome."),
      h("p", null, "Close agreement means the gene’s level is well explained by the rest of the transcriptome in that tissue. Large gaps suggest that tissue-specific factors not captured by co-expression drive it."),
      p.src === "symbol" ? h("p", null, "GTEx values for this gene were matched by symbol, not Ensembl ID.") : null),
    body: h("div", null,
      paired.length ? h("p", { class: "kpi" }, h("strong", null, `${within2}/${paired.length}`),
        " tissues where the model recovers the gene within 2× (tissues with ≥ 1 TPM)") : null,
      tissueChart(data)),
  });
}

function maskingPanel(p: GenePayload, symbol: string, index: GeneIndex, meta: Meta): HTMLElement {
  const contexts = meta.contexts.filter((c) => c.influence);
  const about = h("div", null,
    h("p", null, "In-silico masking. In a tissue context, the model predicts each gene while it is hidden. We compare those predictions when ", h("em", null, symbol), " is visible at its measured level versus also hidden."),
    h("p", null, "Values are the change in predicted log(1+TPM). Blue (+) means seeing ", symbol, " raises the model’s estimate; red (−) means it lowers it. This describes the model’s learned conditional structure in one context. It is not a knockdown experiment and not a causal claim."));
  if (!contexts.length) {
    return panel({ title: "In-silico masking", provenance: "model", source: "BridgeRNA", about,
      body: h("p", { class: "muted" }, "Masking results have not been computed for this deployment yet.") });
  }
  const select = h("select", { "aria-label": "Tissue context" },
    contexts.map((c) => h("option", { value: c.key }, `${c.name} (${c.influence!.sources.toLocaleString()} genes run)`)));
  const body = h("div");
  const draw = () => {
    const c = contexts.find((x) => x.key === select.value)!;
    const block = p.inf?.[c.key];
    const partial = c.influence!.coverage < 0.95;
    replace(body,
      h("div", { class: "two-col" },
        h("div", null,
          h("h3", null, `Seeing ${symbol} shifts predictions for…`),
          block?.out
            ? effectList(block.out, index, { unit: "Δ log1p TPM" })
            : h("p", { class: "muted" }, `Not computed for ${symbol} in this context yet. `,
              `${c.influence!.sources.toLocaleString()} of ${c.influence!.observed_genes.toLocaleString()} genes have been run here.`)),
        h("div", null,
          h("h3", null, `${symbol}’s prediction depends most on…`),
          partial ? h("p", { class: "notice small" }, `Partial run: ranked only among the ${c.influence!.sources} source genes computed so far, not the full transcriptome.`) : null,
          block?.in?.length ? effectList(block.in, index, { unit: "Δ log1p TPM" }) : h("p", { class: "muted" }, "No source gene computed so far moves this gene above the noise floor."))),
      h("p", { class: "muted small" }, `Noise floor ${fmt.num(c.noise_floor ?? 0)}; effects below 2× the floor are omitted.`));
  };
  select.addEventListener("change", draw);
  const withOut = contexts.find((c) => p.inf?.[c.key]?.out);
  if (withOut) select.value = withOut.key;
  draw();
  return panel({ title: "In-silico masking", provenance: "model", source: "BridgeRNA, fold-masked ablation", about,
    body: h("div", null, h("label", { class: "field" }, "Tissue context ", select), body) });
}

// --------------------------------------------------------------- curated panels

function datatypes(dts: { id: string; score: number }[], n = 3) {
  return h("span", { class: "dts" }, [...dts].sort((a, b) => b.score - a.score).slice(0, n)
    .map((d) => h("span", { class: "chip dt", title: `${datatypeLabel(d.id)}: ${d.score.toFixed(2)}` }, datatypeLabel(d.id))));
}

function diseasesPanel(t: TargetInfo): HTMLElement {
  const rows = t.associatedDiseases.rows;
  return panel({
    title: "Disease associations",
    provenance: "curated",
    source: "Open Targets Platform",
    about: "Open Targets integrates genetics (GWAS, rare disease), somatic mutations, drugs, pathways, expression, animal models and text-mined literature into a 0–1 association score. Evidence types are shown per disease.",
    body: h("div", null,
      rows.length ? h("table", { class: "data" },
        h("thead", null, h("tr", null, h("th", null, "Disease"), h("th", null, "Score"), h("th", null, "Strongest evidence"))),
        h("tbody", null, rows.map((r) => h("tr", null,
          h("td", null, h("a", { href: `#/disease/${r.disease.id}` }, r.disease.name)),
          h("td", null, scoreBar(r.score)),
          h("td", null, datatypes(r.datatypeScores))))))
        : h("p", { class: "muted" }, "No disease associations."),
      h("p", { class: "muted small" }, `Top ${rows.length} of ${t.associatedDiseases.count.toLocaleString()} associations. `,
        external(`https://platform.opentargets.org/target/${t.id}/associations`, "See all on Open Targets"))),
  });
}

const STAGE_ORDER = ["APPROVAL", "PHASE_4", "PHASE_3", "PHASE_2", "PHASE_1", "EARLY_PHASE_1", "PRECLINICAL"];
const stageRank = (s: string) => { const i = STAGE_ORDER.indexOf(s); return i < 0 ? 99 : i; };

function drugsPanel(t: TargetInfo): HTMLElement {
  const rows = [...t.drugAndClinicalCandidates.rows].filter((r) => r.drug)
    .sort((a, b) => stageRank(a.maxClinicalStage) - stageRank(b.maxClinicalStage) || a.drug!.name.localeCompare(b.drug!.name));
  return panel({
    title: "Drugs and clinical candidates",
    provenance: "curated",
    source: "Open Targets / ChEMBL",
    body: rows.length
      ? h("table", { class: "data" },
        h("thead", null, h("tr", null, h("th", null, "Drug"), h("th", null, "Max stage"), h("th", null, "Mechanism"), h("th", null, "Indications"))),
        h("tbody", null, rows.slice(0, 25).map((r) => {
          const ds = r.diseases.map((d) => d.disease).filter(Boolean) as { id: string; name: string }[];
          return h("tr", null,
            h("td", null, external(`https://platform.opentargets.org/drug/${r.drug!.id}`, r.drug!.name)),
            h("td", null, stageLabel(r.maxClinicalStage)),
            h("td", { class: "small" }, [...new Set(r.drug!.mechanismsOfAction?.rows.map((m) => m.mechanismOfAction) ?? [])].join("; ") || "–"),
            h("td", { class: "small" }, ds.slice(0, 3).map((d, i) => [i ? ", " : "", h("a", { href: `#/disease/${d.id}` }, d.name)]),
              ds.length > 3 ? h("span", { class: "muted" }, ` +${ds.length - 3}`) : null));
        })))
      : h("p", { class: "muted" }, "No drugs or clinical candidates target this gene in Open Targets."),
  });
}

function interactionsPanel(t: TargetInfo, index: GeneIndex): HTMLElement {
  const best = new Map<string, number>();
  for (const r of t.interactions?.rows ?? []) {
    const sym = r.targetB?.approvedSymbol;
    if (sym && sym !== t.approvedSymbol) best.set(sym, Math.max(best.get(sym) ?? 0, r.score));
  }
  const list = [...best.entries()].sort((a, b) => b[1] - a[1]).slice(0, 30);
  return panel({
    title: "Protein interaction partners",
    provenance: "curated",
    source: "STRING via Open Targets",
    about: "STRING combines experimental, database, co-expression and text-mining evidence into a 0–1 confidence. Compare with the model-implied neighbors above: overlap is corroboration, disagreement is a question.",
    body: list.length
      ? h("ul", { class: "chips" }, list.map(([sym, sc]) =>
        h("li", null, index.bySymbol.has(sym.toUpperCase()) ? geneLink(sym) : h("a", { href: `#/gene/${sym}` }, sym), h("span", { class: "muted" }, ` ${sc.toFixed(2)}`))))
      : h("p", { class: "muted" }, "No STRING interactions recorded."),
  });
}
