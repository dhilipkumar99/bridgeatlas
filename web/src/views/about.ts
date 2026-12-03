import { external, h, replace } from "../dom";
import { loadMeta, type Meta } from "../data";
import { async } from "../components/panel";

export function aboutView(root: HTMLElement): void {
  document.title = "Methods · BridgeAtlas";
  replace(root, h("article", { class: "prose" },
    h("h1", null, "Methods and limitations"),

    h("h2", null, "The model"),
    h("p", null, "BridgeRNA (NASA Ames) is a 45.6M-parameter transformer over 15,165 canonical genes. It takes one sample’s natural log(1+TPM) profile, with some genes replaced by a mask token, and predicts the hidden values. It was trained with 15% masking on 640,000 samples, with the loss applied only to masked positions. BridgeAtlas uses the published weights unchanged, pinned by commit and SHA-256 (see provenance below)."),

    h("h2", null, "Tissue contexts and predictability"),
    h("p", null, "The model needs a transcriptome to condition on. We use GTEx v8 per-tissue median TPM (54 tissues), mapped to the model vocabulary by Ensembl ID through HGNC, with a symbol fallback. Genes absent from GTEx get the explicit mask token and are never treated as zero. Genes are split into 7 fixed folds (~14% each, close to the training ratio). Each fold is masked in turn, so every gene is predicted exactly once while hidden. That prediction is the orange point in the tissue panel."),

    h("h2", null, "Model-implied neighbors"),
    h("p", null, "During those masked passes we record the model’s final hidden state at each hidden gene. For each tissue the matrix is centered, then tissues are concatenated, and genes are compared by cosine similarity. Strength is calibrated against the cosine distribution of random gene pairs."),
    h("p", null, "We first tried the model’s learned gene-identity embedding table. It is near-orthogonal: the best non-self cosines match the null 99.99th percentile, and the lists show no recoverable biology. The model uses it as a positional identifier, so we do not show it. The contextual states recover known programs such as interferon response, mitosis, ribosome, liver secretome and T/NK cytotoxicity."),

    h("h2", null, "In-silico masking"),
    h("p", null, "Because the training loss covers only masked positions, outputs at visible positions are unconstrained and are never read. For source gene X and each fold k, we compare the predictions for fold k’s hidden genes when X is visible versus also hidden (for X’s own fold, X is revealed instead). The result is E[Y | X seen] − E[Y | X hidden] for every Y, each measured in the trained regime with ~86% of the transcriptome visible. That costs 7 forward passes per source gene per context. A numerical noise floor is measured per context, and effects under twice the floor are dropped."),

    h("h2", null, "Curated sources"),
    h("ul", null,
      h("li", null, external("https://platform.opentargets.org", "Open Targets Platform"), ": gene–disease associations and evidence types, drugs and clinical candidates (ChEMBL), STRING interactions."),
      h("li", null, external("https://mygene.info", "MyGene.info"), ": NCBI Gene summaries and identifier lookup for genes outside the model vocabulary."),
      h("li", null, external("https://www.genenames.org", "HGNC"), ": approved symbols, aliases and identifiers (bundled at build time).")),

    h("h2", null, "Limitations"),
    h("ul", null,
      h("li", null, "Nothing on this site from the model is a causal, regulatory, diagnostic or clinical claim. The model card states it is not a clinical diagnostic or a causal pathway assay."),
      h("li", null, "Tissue medians are not real samples. Results may differ in individual samples, disease states, cell types or other assays."),
      h("li", null, "Co-expression can reflect shared cell-type composition rather than shared mechanism."),
      h("li", null, "The vocabulary is fixed. Some well-known genes (for example GAPDH, HBB, CD8A) are not modeled."),
      h("li", null, "Partial masking runs rank “depends on” lists only among the genes computed so far, and the page says so.")),

    h("h2", null, "Provenance of this build"),
    async(loadMeta(), provenance, "Loading provenance"),

    h("h2", null, "Credits and license"),
    h("p", null, "BridgeRNA by W. Alvarado, J. Casaletto, A. Saravia-Butler et al., NASA Ames Research Center, Apache-2.0. GTEx Consortium. HGNC. Open Targets. STRING. MyGene.info. BridgeAtlas is an independent open-source project and is not affiliated with or endorsed by NASA or any of these organizations.")));
}

function provenance(m: Meta): Node {
  const rows: [string, string][] = [
    ["Model", `${m.model.repo ?? "?"} @ ${m.model.revision?.slice(0, 12) ?? "?"}`],
    ["Weights SHA-256", m.model.sha256 ?? "?"],
    ...Object.entries(m.sources).map(([k, v]) => [`${k.toUpperCase()} (${v.retrieved})`, v.sha256] as [string, string]),
    ["Neighbor space", `${m.neighbors.space}; ${m.neighbors.contexts.length} contexts`],
    ...m.contexts.filter((c) => c.influence).map((c) => [`Masking: ${c.name}`,
      `${c.influence!.sources} source genes (${(c.influence!.coverage * 100).toFixed(1)}% of observed), ${c.influence!.folds} folds`] as [string, string]),
  ];
  const recon = m.contexts.filter((c) => c.recon_pearson_log1p != null).map((c) => c.recon_pearson_log1p!);
  if (recon.length) rows.push(["Masked reconstruction r (log1p), per tissue",
    `median ${recon.sort((a, b) => a - b)[Math.floor(recon.length / 2)].toFixed(3)}, range ${recon[0].toFixed(3)}–${recon[recon.length - 1].toFixed(3)}`]);
  return h("table", { class: "data prov" }, h("tbody", null, rows.map(([k, v]) => h("tr", null, h("th", null, k), h("td", { class: "mono" }, v)))));
}
