import { h, replace } from "../dom";
import { loadIndex, searchGenes } from "../data";
import { lookupHumanGene, searchDiseases } from "../api";

interface Option { label: string; detail: string; href: string; kind: "gene" | "disease" | "external" }

/** Combobox over modeled genes (local, instant) + diseases and other human genes (remote). */
export function searchBox(opts: { autofocus?: boolean; large?: boolean } = {}): HTMLElement {
  const listId = `sb-${Math.random().toString(36).slice(2, 8)}`;
  const input = h("input", {
    type: "search", class: "search-input", placeholder: "Gene (TP53, p53, ENSG…) or disease (lupus, asthma…)",
    "aria-label": "Search genes and diseases", role: "combobox", "aria-expanded": "false",
    "aria-controls": listId, "aria-autocomplete": "list", autocomplete: "off", spellcheck: "false",
    autofocus: opts.autofocus,
  });
  const list = h("ul", { class: "search-list", id: listId, role: "listbox", hidden: true });
  const root = h("form", { class: `search ${opts.large ? "large" : ""}`, role: "search" }, input, list);

  let options: Option[] = [];
  let active = -1;
  let seq = 0;

  const render = () => {
    list.hidden = options.length === 0;
    input.setAttribute("aria-expanded", String(!list.hidden));
    replace(list, options.map((o, i) =>
      h("li", {
        role: "option", id: `${listId}-${i}`, class: `opt ${o.kind}`, "aria-selected": String(i === active),
        onmousedown: (e: Event) => { e.preventDefault(); go(o); },
      },
      h("span", { class: "kind" }, o.kind === "disease" ? "Disease" : o.kind === "gene" ? "Gene" : "Gene*"),
      h("span", { class: "label" }, o.label),
      h("span", { class: "detail" }, o.detail))));
    if (active >= 0) input.setAttribute("aria-activedescendant", `${listId}-${active}`);
    else input.removeAttribute("aria-activedescendant");
  };

  const go = (o: Option) => {
    location.hash = o.href;
    input.value = "";
    options = []; active = -1; render();
    input.blur();
  };

  const update = async () => {
    const q = input.value.trim();
    const mine = ++seq;
    if (!q) { options = []; render(); return; }
    const index = await loadIndex();
    const genes: Option[] = searchGenes(index, q, 6).map(({ row, why }) => ({
      kind: "gene", label: row.symbol, detail: why && why !== row.name ? `${row.name} · ${why}` : row.name,
      href: `#/gene/${encodeURIComponent(row.symbol)}`,
    }));
    options = genes; active = genes.length ? 0 : -1; render();
    if (q.length < 3) return;
    await new Promise((r) => setTimeout(r, 180)); // debounce remote calls
    if (mine !== seq) return;
    const [dz, ext] = await Promise.allSettled([
      searchDiseases(q),
      genes.length ? Promise.resolve([]) : lookupHumanGene(q),
    ]);
    if (mine !== seq) return;
    const diseases: Option[] = dz.status === "fulfilled"
      ? dz.value.slice(0, 5).map((d) => ({ kind: "disease", label: d.name, detail: d.id, href: `#/disease/${d.id}` }))
      : [];
    const others: Option[] = ext.status === "fulfilled"
      ? ext.value.filter((g) => !index.bySymbol.has(g.symbol.toUpperCase())).slice(0, 3).map((g) => ({
        kind: "external", label: g.symbol, detail: `${g.name} · not in model vocabulary`,
        href: `#/gene/${encodeURIComponent(g.symbol)}`,
      }))
      : [];
    // Free text that matches no modeled gene is more likely a disease than a gene.
    options = genes.length ? [...genes, ...diseases] : [...diseases, ...others];
    if (active < 0 && options.length) active = 0;
    render();
  };

  input.addEventListener("input", update);
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!options.length) return;
      active = (active + (e.key === "ArrowDown" ? 1 : -1) + options.length) % options.length;
      render();
    } else if (e.key === "Escape") {
      options = []; render();
    }
  });
  input.addEventListener("blur", () => setTimeout(() => { list.hidden = true; input.setAttribute("aria-expanded", "false"); }, 120));
  input.addEventListener("focus", () => { if (options.length) render(); });
  root.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (active >= 0 && options[active]) return go(options[active]);
    const q = input.value.trim();
    if (q) location.hash = `#/gene/${encodeURIComponent(q)}`;
  });
  return root;
}
