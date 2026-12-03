// Request protocol shared with precompute/bridgeatlas/request.py. Pure functions only (no Vite, no DOM), so
// scripts/check-protocol.ts can run them in Node and compare against the ids pinned in the Python tests.

export const METHOD = "v1";

export interface Request { context: string; genes: string[]; label: string }

/** base64url(JSON), unpadded: the code researchers paste into the notebook. */
export function encodeRequest(r: Request): string {
  const json = JSON.stringify({ v: 1, context: r.context, genes: r.genes, label: r.label });
  let bin = "";
  for (const b of new TextEncoder().encode(json)) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

/** Where the result will appear: depends only on what is computed (method, tissue, set of genes). */
export async function requestId(context: string, genes: string[]): Promise<string> {
  const canonical = `${METHOD}|${context}|${[...new Set(genes)].sort().join(",")}`;
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(canonical));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("").slice(0, 16);
}
