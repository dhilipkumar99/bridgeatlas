import { external, fmt, geneLink, h, replace } from "../dom";
import type { GeneIndex, Meta } from "../data";
import {
  COLAB_URL, MAX_GENES, NOTEBOOK_FILE, RESULTS_REPO, encodeRequest, estimateMinutes, findResult, importResultFile,
  requestId, resultUrl, type RequestResult,
} from "../compute";
import { effectList } from "./charts";
import { panel } from "./panel";

const POLL_MS = 20_000;
const POLL_FOR_MS = 60 * 60_000;

/**
 * "Run this on a free GPU": builds a request for the chosen tissue and genes, shows it if anyone has already
 * computed it, otherwise walks the researcher through the Colab notebook and watches for the result to appear.
 */
export function computePanel(o: {
  title: string;
  genes: string[];          // modeled symbols, most relevant first
  label: string;            // shown with the result (gene or disease name)
  meta: Meta;
  index: GeneIndex;
  sizes?: number[];         // offer "top N genes" choices (disease pages)
  about: Node | string;
}): HTMLElement {
  const contexts = [...o.meta.contexts].sort((a, b) => a.name.localeCompare(b.name));
  const tissue = h("select", { "aria-label": "Tissue" }, contexts.map((c) => h("option", { value: c.key }, c.name)));
  tissue.value = contexts.some((c) => c.key === "whole_blood") ? "whole_blood" : contexts[0].key;
  const sizes = (o.sizes ?? []).filter((n) => n <= Math.min(o.genes.length, MAX_GENES));
  if (o.sizes && !sizes.length) sizes.push(Math.min(o.genes.length, MAX_GENES));
  const size = sizes.length > 1
    ? h("select", { "aria-label": "Number of genes" }, sizes.map((n) => h("option", { value: String(n) }, `top ${n}`)))
    : null;
  if (size) size.value = String(sizes[Math.min(1, sizes.length - 1)]);

  const body = h("div", { class: "compute-body" });
  let generation = 0; // invalidates polls and checks from an earlier selection
  let pollTimer = 0;
  const stopPolling = () => { clearTimeout(pollTimer); pollTimer = 0; };

  const genes = () => o.genes.slice(0, size ? Number(size.value) : sizes[0] ?? o.genes.length);

  async function refresh() {
    stopPolling();
    const gen = ++generation;
    const req = { context: tissue.value, genes: genes(), label: o.label };
    replace(body, h("p", { class: "muted", role: "status" }, "Checking for an existing result…"));
    const id = await requestId(req.context, req.genes);
    let found: RequestResult | null = null;
    let error: unknown = null;
    try { found = await findResult(id); } catch (e) { error = e; }
    if (gen !== generation) return;
    if (found) return replace(body, resultView(found, o.index));
    replace(body, steps(req, id, gen, error));
  }

  function steps(req: { context: string; genes: string[]; label: string }, id: string, gen: number, error: unknown) {
    const code = encodeRequest(req);
    const status = h("p", { class: "muted small", role: "status", "aria-live": "polite" },
      error ? `Could not reach the results repo (${error instanceof Error ? error.message : error}).` : "Not computed yet.");
    const startedAt = { t: 0 };

    const poll = async () => {
      if (gen !== generation || !body.isConnected) return stopPolling();
      try {
        const r = await findResult(id);
        if (gen !== generation) return;
        if (r) { stopPolling(); return replace(body, resultView(r, o.index, true)); }
        status.textContent = `Waiting for the result… last checked ${new Date().toLocaleTimeString()}. This page updates on its own.`;
      } catch (e) {
        status.textContent = `Could not check (${e instanceof Error ? e.message : e}); retrying.`;
      }
      if (Date.now() - startedAt.t < POLL_FOR_MS) pollTimer = window.setTimeout(poll, POLL_MS);
      else status.textContent = "Stopped watching after an hour. Use “Check now” once the notebook has finished.";
    };
    const watch = () => {
      if (pollTimer) return;
      startedAt.t = Date.now();
      status.textContent = "Watching for the result. This page updates on its own when the notebook finishes.";
      pollTimer = window.setTimeout(poll, POLL_MS);
    };

    const codeBox = h("input", { class: "code", readonly: true, value: code, "aria-label": "Request code", onfocus: (e: Event) => (e.target as HTMLInputElement).select() });
    const copyBtn = h("button", { type: "button", class: "btn" }, "Copy");
    copyBtn.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(code); copyBtn.textContent = "Copied ✓"; }
      catch { codeBox.select(); copyBtn.textContent = "Press ⌘C / Ctrl+C"; }
      watch();
    });

    const open = COLAB_URL
      ? h("a", { class: "btn primary", href: COLAB_URL, target: "_blank", rel: "noopener noreferrer", onclick: watch }, "Open the notebook in Colab ↗")
      : h("span", null,
        h("a", { class: "btn primary", href: NOTEBOOK_FILE, download: "bridgeatlas_request.ipynb", onclick: watch }, "Download the notebook"),
        " then on ", external("https://colab.research.google.com/#create=true", "colab.research.google.com"), " choose ", h("em", null, "File → Upload notebook"), ".");

    const file = h("input", { type: "file", accept: ".json,application/json", hidden: true });
    file.addEventListener("change", async () => {
      const f = file.files?.[0];
      if (!f) return;
      try {
        const r = await importResultFile(f);
        stopPolling();
        replace(body, resultView(r, o.index, true));
      } catch (e) { status.textContent = e instanceof Error ? e.message : String(e); }
    });

    const n = req.genes.length;
    return h("div", null,
      h("p", null, `Not computed yet for ${n === 1 ? req.genes[0] : `these ${n} genes`} in ${contexts.find((c) => c.key === req.context)?.name}. `,
        `Run it on a free Google Colab GPU: about ${estimateMinutes(n)} min of model time plus ~3 min setup (estimate).`),
      h("ol", { class: "steps" },
        h("li", null, h("strong", null, "Copy the request code"), h("div", { class: "code-row" }, codeBox, copyBtn)),
        h("li", null, h("strong", null, "Open the notebook. "), open),
        h("li", null, h("strong", null, "In Colab: "), h("em", null, "Runtime → Change runtime type → T4 GPU"),
          ", paste the code into ", h("code", null, "REQUEST"), ", then ", h("em", null, "Runtime → Run all"), ".")),
      status,
      h("div", { class: "row-actions" },
        h("button", { type: "button", class: "link-btn", onclick: () => { stopPolling(); startedAt.t = Date.now(); void poll(); } }, "Check now"),
        h("button", { type: "button", class: "link-btn", onclick: () => file.click() }, "Load a result file"), file,
        h("span", { class: "muted small" }, `Results are published to `, external(`https://huggingface.co/datasets/${RESULTS_REPO}`, RESULTS_REPO), ` as `, h("code", null, `${id}.json`), ".")));
  }

  tissue.addEventListener("change", refresh);
  size?.addEventListener("change", refresh);
  const controls = h("div", { class: "compute-controls" },
    h("label", { class: "field" }, "Tissue ", tissue),
    size ? h("label", { class: "field" }, "Genes ", size) : null);
  void refresh();
  return panel({ title: o.title, provenance: "model", source: "BridgeRNA, run on demand", about: o.about,
    body: h("div", null, controls, body) });
}

/** Render a computed request: one gene -> its effect list; a gene set -> combined shift, links within, per gene. */
export function resultView(r: RequestResult, index: GeneIndex, fresh = false): HTMLElement {
  const sym = (i: number) => index.rows[i]?.symbol ?? `#${i}`;
  const when = new Date(r.computed.at);
  const head = h("p", { class: "muted small result-meta" },
    fresh ? h("span", { class: "chip ok" }, "New") : null, " ",
    `${r.request.context_name} · ${r.sources.length} gene${r.sources.length === 1 ? "" : "s"} · computed ${when.toLocaleDateString()} on ${r.computed.device} in ${Math.round(r.computed.seconds)} s · `,
    h("a", { href: resultUrl(r.id), target: "_blank", rel: "noopener noreferrer" }, "JSON"));
  const skipped = r.skipped.length
    ? h("p", { class: "notice small" }, `Not measured in this tissue, so not masked: ${r.skipped.join(", ")}.`) : null;
  const floor = h("p", { class: "muted small" }, `Δ predicted log(1+TPM). Effects smaller than ${fmt.num(r.min_effect ?? 2 * r.noise_floor, 4)} are omitted (numerical noise floor ${fmt.num(r.noise_floor, 4)}).`);

  if (r.sources.length === 1) {
    const s = r.sources[0];
    return h("div", null, head, skipped,
      h("h3", null, `Seeing ${s.gene} shifts predictions for…`),
      effectList(s.out, index, { limit: 20, unit: "Δ log1p TPM" }), floor);
  }

  const pick = h("select", { "aria-label": "Source gene" }, r.sources.map((s, k) => h("option", { value: String(k) }, `${s.gene} (${fmt.num(s.tpm)} TPM)`)));
  const per = h("div");
  const drawPer = () => replace(per, effectList(r.sources[Number(pick.value)].out, index, { limit: 15, unit: "Δ log1p TPM" }));
  pick.addEventListener("change", drawPer);
  drawPer();

  return h("div", null, head, skipped,
    h("div", { class: "two-col" },
      h("div", null,
        h("h3", null, "Combined shift from the whole set"),
        h("p", { class: "muted small" }, `Summed over the ${r.sources.length} genes; genes in the set are excluded. Count = members moving it above the floor.`),
        r.combined.length
          ? h("ol", { class: "effects" }, r.combined.slice(0, 20).map(([j, v, n]) =>
            h("li", null, geneLink(sym(j)), h("span", { class: "muted small" }, ` ${n}/${r.sources.length}`), h("span", { class: "val" }, fmt.signed(v)))))
          : h("p", { class: "muted" }, "No gene outside the set is shifted above the noise floor.")),
      h("div", null,
        h("h3", null, "Strongest links within the set"),
        r.within.length
          ? h("table", { class: "data" },
            h("thead", null, h("tr", null, h("th", null, "Seeing"), h("th", null, "shifts"), h("th", { class: "num" }, "Δ"))),
            h("tbody", null, r.within.slice(0, 12).map(([s, t, v]) =>
              h("tr", null, h("td", null, geneLink(sym(s))), h("td", null, geneLink(sym(t))), h("td", { class: "num" }, fmt.signed(v))))))
          : h("p", { class: "muted" }, "No member shifts another above the noise floor."))),
    h("h3", null, "Per gene"),
    h("label", { class: "field" }, "Seeing ", pick, " shifts predictions for…"),
    per, floor);
}
