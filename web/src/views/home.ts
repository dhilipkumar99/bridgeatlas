import { h, replace } from "../dom";
import { loadMeta } from "../data";
import { searchBox } from "../components/search";

const EXAMPLES: [string, string][] = [
  ["STAT1", "#/gene/STAT1"],
  ["p53", "#/gene/p53"],
  ["CDK1", "#/gene/CDK1"],
  ["ALB", "#/gene/ALB"],
  ["Systemic lupus erythematosus", "#/disease/MONDO_0007915"],
  ["Alzheimer disease", "#/disease/MONDO_0004975"],
];

export function homeView(root: HTMLElement): void {
  document.title = "BridgeAtlas · gene and disease lookup with the NASA BridgeRNA model";
  const status = h("p", { class: "muted small status" });
  loadMeta().then((m) => {
    const inf = m.contexts.filter((c) => c.influence);
    status.textContent = `${m.num_genes.toLocaleString()} modeled genes · ${m.contexts.filter((c) => c.baseline).length} tissue contexts` +
      (inf.length ? ` · in-silico masking in ${inf.map((c) => `${c.name} (${c.influence!.sources.toLocaleString()} genes)`).join(", ")}` : "");
  }, () => { status.textContent = "Precomputed data not found. Run the precompute pipeline (see README)."; });

  replace(root,
    h("section", { class: "hero" },
      h("h1", null, "Look up a gene or disease.", h("br"), "See what is known, and what a transcriptome model learned."),
      h("p", { class: "lede" },
        "BridgeAtlas puts curated evidence (Open Targets, STRING, NCBI) next to precomputed views from ",
        h("a", { href: "https://huggingface.co/nasa-compbio/NASA-BridgeRNA-Foundation-Model", target: "_blank", rel: "noopener" }, "NASA’s BridgeRNA"),
        ", a foundation model trained on 640,000 bulk RNA-seq profiles. Every panel says which kind of evidence it shows."),
      searchBox({ autofocus: true, large: true }),
      h("p", { class: "examples" }, "Try: ", EXAMPLES.map(([label, href], i) => [i ? " · " : "", h("a", { href }, label)])),
      status),
    h("section", { class: "cards" },
      card("Model-implied neighbors", "model",
        "Genes the model represents alike when inferring them from the rest of the transcriptome, across 54 tissues. A learned co-expression prior, calibrated against random pairs."),
      card("Tissue predictability", "model",
        "How well the model recovers each gene’s GTEx tissue expression when the gene is hidden. Shows where a gene’s level is explained by its context."),
      card("In-silico masking", "model",
        "Which genes’ predictions move when the model can or cannot see this gene. A directional view of the model’s conditional structure."),
      card("Curated evidence", "curated",
        "Disease associations with evidence types, drugs and clinical candidates, protein interactions and gene summaries, fetched live.")),
    h("section", { class: "caveat" },
      h("h2", null, "What this is not"),
      h("p", null, "BridgeRNA is a masked-expression model. It contains no disease labels, literature or interaction database. Its outputs here are research hypotheses about co-expression structure. They are not causal, regulatory, diagnostic or clinical claims. Disease information on this site comes only from curated sources. ",
        h("a", { href: "#/about" }, "Methods and limitations"), ".")));
}

function card(title: string, kind: "model" | "curated", text: string) {
  return h("article", { class: `card ${kind}` },
    h("span", { class: `badge ${kind}` }, kind === "model" ? "Model-derived" : "Curated"),
    h("h3", null, title), h("p", null, text));
}
