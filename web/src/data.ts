// Static, precomputed artifacts produced by precompute/ (bridgeatlas export).

export interface ContextMeta {
  key: string;
  name: string;
  baseline: boolean;
  recon_pearson_log1p?: number;
  noise_floor?: number;
  influence: null | { sources: number; observed_genes: number; coverage: number; folds: number };
}

export interface Meta {
  schema: number;
  num_genes: number;
  model: { repo?: string; revision?: string; sha256?: string };
  sources: Record<string, { url: string; sha256: string; retrieved: string }>;
  contexts: ContextMeta[];
  neighbors: {
    k: number; metric: string; space: string; contexts: string[];
    null: { quantiles: Record<string, number>; mean: number; sd: number };
  };
}

export interface GeneRow {
  idx: number;
  symbol: string;
  name: string;
  ensembl: string;
  entrez: string;
  aliases: string[];
}

/** [gene index, value] */
export type Pair = [number, number];

export interface GenePayload {
  i: number;
  nb: Pair[];
  tpm: (number | null)[];
  pred: (number | null)[];
  src: "ensembl" | "symbol" | "missing";
  inf?: Record<string, { out?: Pair[]; in: Pair[] }>;
}

export interface GeneIndex {
  rows: GeneRow[];
  bySymbol: Map<string, GeneRow>;  // upper-cased symbol
  byAlias: Map<string, GeneRow[]>; // upper-cased alias / previous symbol
  byEnsembl: Map<string, GeneRow>;
  byEntrez: Map<string, GeneRow>;
}

export const dataUrl = (path: string) => `${import.meta.env.BASE_URL}data/${path}`;

async function getJSON<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json() as Promise<T>;
}

let metaP: Promise<Meta> | null = null;
export const loadMeta = () => (metaP ??= getJSON<Meta>(dataUrl("meta.json")));

let indexP: Promise<GeneIndex> | null = null;
export function loadIndex(): Promise<GeneIndex> {
  return (indexP ??= getJSON<{ rows: [string, string, string, string, string][] }>(dataUrl("genes.json")).then(
    ({ rows }) => {
      const idx: GeneIndex = { rows: [], bySymbol: new Map(), byAlias: new Map(), byEnsembl: new Map(), byEntrez: new Map() };
      rows.forEach(([symbol, name, ensembl, entrez, aliases], i) => {
        const row: GeneRow = { idx: i, symbol, name, ensembl, entrez, aliases: aliases ? aliases.split("|") : [] };
        idx.rows.push(row);
        idx.bySymbol.set(symbol.toUpperCase(), row);
        if (ensembl) idx.byEnsembl.set(ensembl, row);
        if (entrez) idx.byEntrez.set(entrez, row);
        for (const a of row.aliases) {
          const k = a.toUpperCase();
          const list = idx.byAlias.get(k);
          if (list) list.push(row); else idx.byAlias.set(k, [row]);
        }
      });
      return idx;
    },
  ));
}

const geneCache = new Map<number, Promise<GenePayload>>();
export function loadGene(i: number): Promise<GenePayload> {
  let p = geneCache.get(i);
  if (!p) {
    p = getJSON<GenePayload>(dataUrl(`g/${i}.json`));
    p.catch(() => geneCache.delete(i));
    geneCache.set(i, p);
  }
  return p;
}

/** Resolve whatever a researcher typed (symbol, alias, Ensembl, Entrez) to a modeled gene. */
export function resolveGene(index: GeneIndex, q: string): GeneRow | null {
  const t = q.trim();
  const u = t.toUpperCase();
  if (!u) return null;
  return index.bySymbol.get(u)
    ?? index.byEnsembl.get(u.split(".")[0])
    ?? index.byEntrez.get(t)
    ?? (index.byAlias.get(u)?.length === 1 ? index.byAlias.get(u)![0] : null);
}

export interface GeneHit { row: GeneRow; why: string; rank: number }

export function searchGenes(index: GeneIndex, q: string, limit = 8): GeneHit[] {
  const u = q.trim().toUpperCase();
  if (!u) return [];
  const hits = new Map<number, GeneHit>();
  const add = (row: GeneRow, rank: number, why: string) => {
    const prev = hits.get(row.idx);
    if (!prev || prev.rank > rank) hits.set(row.idx, { row, rank, why });
  };
  const exact = index.bySymbol.get(u);
  if (exact) add(exact, 0, "");
  const ens = index.byEnsembl.get(u.split(".")[0]);
  if (ens) add(ens, 1, u);
  const ez = index.byEntrez.get(u);
  if (ez) add(ez, 1, `Entrez ${u}`);
  for (const row of index.byAlias.get(u) ?? []) add(row, 1, `alias ${u}`);
  if (hits.size < limit) {
    for (const row of index.rows) {
      const sym = row.symbol.toUpperCase();
      if (sym.startsWith(u)) add(row, 2 + sym.length / 100, "");
      else if (u.length >= 3 && row.name.toUpperCase().includes(u)) add(row, 4, row.name);
      else if (u.length >= 2) {
        const a = row.aliases.find((x) => x.toUpperCase().startsWith(u));
        if (a) add(row, 3, `alias ${a}`);
      }
    }
  }
  return [...hits.values()].sort((a, b) => a.rank - b.rank || a.row.symbol.localeCompare(b.row.symbol)).slice(0, limit);
}

/** Neighbor strength relative to the null distribution of random gene pairs. */
export function strength(meta: Meta, cos: number): "strong" | "moderate" | "weak" {
  const q = meta.neighbors.null.quantiles;
  if (cos >= q["0.9999"]) return "strong";
  if (cos >= q["0.999"]) return "moderate";
  return "weak";
}
