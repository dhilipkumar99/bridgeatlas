// On-demand model runs: the browser half of the round trip in precompute/bridgeatlas/request.py.
//
//   page -> request code -> Colab notebook (free GPU) -> results/<id>.json in a public HF dataset -> page
//
// The id depends only on what is computed, so the page knows where the result will appear before it exists, and a
// result computed once is served to everyone. `requestId` must equal Python's `request_id` (pinned in
// precompute/tests/test_request.py and checked against the same values by web/scripts/check-protocol.ts).

export { encodeRequest, requestId, type Request } from "./protocol";

const env = import.meta.env;

/** Public Hugging Face dataset repo the notebook publishes results to (and serves the notebook's code from). */
export const RESULTS_REPO: string = env.VITE_RESULTS_REPO || "mortesilencio/bridgeatlas-results";
/** One-click Colab link. Set automatically on GitHub Pages builds (vite.config.ts); empty = download instead. */
export const COLAB_URL: string = env.VITE_COLAB_URL || "";
export const NOTEBOOK_FILE = `${env.BASE_URL}bridgeatlas_request.ipynb`;

export const MAX_GENES = 60;
export const SECONDS_PER_PASS_T4 = 1.5; // estimate for display only; results report the measured time

/** [gene index, value] */
type Pair = [number, number];

export interface RequestResult {
  schema: 1;
  id: string;
  method: string;
  request: { context: string; context_name: string; genes: string[]; label: string };
  computed: { at: string; device: string; seconds: number; dtype: string; folds: number; seed: number; model_sha256: string };
  noise_floor: number;
  min_effect?: number;  // listing threshold actually applied (absent in early results)
  sources: { gene: string; i: number; tpm: number; out: Pair[] }[];
  within: [number, number, number][];   // [source, target, effect], both in the request
  combined: [number, number, number][]; // [target, summed effect, number of sources above the floor]
  skipped: string[];
}

export const resultUrl = (id: string) =>
  `https://huggingface.co/datasets/${RESULTS_REPO}/resolve/main/results/${id}.json`;

const LOCAL = (id: string) => `bridgeatlas:result:${id}`;

function isResult(x: unknown): x is RequestResult {
  const r = x as RequestResult;
  return !!r && r.schema === 1 && typeof r.id === "string" && Array.isArray(r.sources) && !!r.request?.context;
}

/** A result for this id: from this browser (loaded files) or the public results repo. null = not computed yet. */
export async function findResult(id: string): Promise<RequestResult | null> {
  const local = localStorage.getItem(LOCAL(id));
  if (local) {
    try { const r = JSON.parse(local); if (isResult(r)) return r; } catch { /* fall through */ }
    localStorage.removeItem(LOCAL(id));
  }
  // HF answers 404 for a missing file and 401 for a missing (or private) repo: both mean "not available yet".
  const res = await fetch(resultUrl(id), { cache: "no-store" });
  if (res.status === 404 || res.status === 401) return null;
  if (!res.ok) throw new Error(`results repo: HTTP ${res.status}`);
  const r = await res.json();
  if (!isResult(r)) throw new Error("results repo returned an unrecognized file");
  return r;
}

/** Load a result JSON downloaded from the notebook; remembered in this browser. */
export async function importResultFile(file: File): Promise<RequestResult> {
  let r: unknown;
  try { r = JSON.parse(await file.text()); } catch { throw new Error(`${file.name} is not JSON`); }
  if (!isResult(r)) throw new Error(`${file.name} is not a BridgeAtlas result file`);
  try { localStorage.setItem(LOCAL(r.id), JSON.stringify(r)); } catch { /* storage full: still shown this visit */ }
  return r;
}

/** Rough wall-clock estimate shown before running: baseline (7 + noise passes) + 7 passes per gene. */
export function estimateMinutes(genes: number): number {
  return Math.max(1, Math.round(((genes + 2) * 7 * SECONDS_PER_PASS_T4) / 60));
}
