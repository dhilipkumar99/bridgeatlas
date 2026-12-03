import { h, replace } from "../dom";
import { searchBox } from "../components/search";

const EXAMPLES: [string, string][] = [
  ["STAT1", "#/gene/STAT1"],
  ["p53", "#/gene/p53"],
  ["CDK1", "#/gene/CDK1"],
  ["ALB", "#/gene/ALB"],
  ["Systemic lupus erythematosus", "#/disease/MONDO_0007915"],
  ["Alzheimer disease", "#/disease/MONDO_0004975"],
];

const NASA_RELEASE = "https://science.nasa.gov/science-research/biological-foundation-model-open-source/";

export function homeView(root: HTMLElement): void {
  document.title = "BridgeAtlas · gene and disease lookup with the NASA BridgeRNA model";
  replace(root,
    h("section", { class: "hero" },
      h("h1", null, "Look up a gene or disease.", h("br"), "See what is known, and what a transcriptome model learned."),
      h("p", { class: "lede" },
        "BridgeAtlas puts curated evidence (Open Targets, STRING, NCBI) next to precomputed views from ",
        h("a", { href: "https://huggingface.co/nasa-compbio/NASA-BridgeRNA-Foundation-Model", target: "_blank", rel: "noopener" }, "NASA’s BridgeRNA"),
        ", a foundation model trained on 640,000 bulk RNA-seq profiles. Every panel says which kind of evidence it shows."),
      searchBox({ autofocus: true, large: true }),
      h("p", { class: "examples" }, "Try: ", EXAMPLES.map(([label, href], i) => [i ? " · " : "", h("a", { href }, label)]))),
    h("section", { class: "intro" },
      h("p", null,
        "On Dec 1st, NASA released BridgeRNA, the fifth of their open-source foundation models. BridgeRNA is trained on NASA’s Open Science Data Repository and NIH Gene Expression Omnibus data processed by ARCHS4, covering human and mouse samples",
        h("sup", { class: "fn" }, h("a", { href: NASA_RELEASE, target: "_blank", rel: "noopener noreferrer", "aria-label": "Source 1: NASA announcement" }, "*1")),
        ". NASA lists uses including predicting patient survival and drug sensitivity across cancer types, identifying genes linked to conditions, and filling in missing values in gene-expression datasets. In NASA’s tests, BridgeRNA kept a correlation of nearly 0.90 between predicted and measured gene expression after 70% of the data was removed, where 1.0 is a perfect match, and outperformed the other models tested, including other much larger models."),
      h("p", null,
        "BridgeAtlas is a platform that can be used to browse previously annotated results of BridgeRNA gene expression analysis. Search diseases or genes to find nearest neighbors. BridgeRNA and BridgeAtlas do ",
        h("strong", null, "NOT"), " predict causal or diagnostic associations. Additional analysis utilizing in-silico masking of associated genes can be performed via a linked Google Colab request. For additional questions, help, and support email ",
        h("a", { href: "mailto:cell.ai.solutions@gmail.com" }, "cell.ai.solutions@gmail.com"), "."),
      h("p", { class: "footnote muted small" }, h("span", null, "*1 "), h("a", { href: NASA_RELEASE, target: "_blank", rel: "noopener noreferrer" }, NASA_RELEASE))));
}
