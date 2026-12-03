// Live, curated knowledge sources. All are public, keyless and CORS-enabled.

const OT = "https://api.platform.opentargets.org/api/v4/graphql";
const MYGENE = "https://mygene.info/v3";

const cache = new Map<string, Promise<unknown>>();

function cached<T>(key: string, fn: () => Promise<T>): Promise<T> {
  let p = cache.get(key) as Promise<T> | undefined;
  if (!p) {
    p = fn();
    p.catch(() => cache.delete(key));
    cache.set(key, p);
  }
  return p;
}

async function ot<T>(query: string, variables: Record<string, unknown>): Promise<T> {
  const r = await fetch(OT, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ query, variables }),
  });
  if (!r.ok) throw new Error(`Open Targets: HTTP ${r.status}`);
  const body = await r.json();
  if (body.errors?.length) throw new Error(`Open Targets: ${body.errors[0].message}`);
  return body.data as T;
}

export interface Datatype { id: string; score: number }

export interface TargetInfo {
  id: string;
  approvedSymbol: string;
  approvedName: string;
  functionDescriptions: string[];
  associatedDiseases: { count: number; rows: { score: number; disease: { id: string; name: string }; datatypeScores: Datatype[] }[] };
  drugAndClinicalCandidates: {
    count: number;
    rows: {
      maxClinicalStage: string;
      drug: { id: string; name: string; mechanismsOfAction: { rows: { mechanismOfAction: string }[] } | null } | null;
      diseases: { disease: { id: string; name: string } | null }[];
    }[];
  };
  interactions: { count: number; rows: { score: number; targetB: { id: string; approvedSymbol: string } | null }[] } | null;
}

const TARGET_Q = `query Target($id: String!) {
  target(ensemblId: $id) {
    id approvedSymbol approvedName functionDescriptions
    associatedDiseases(page: { index: 0, size: 25 }) {
      count rows { score disease { id name } datatypeScores { id score } }
    }
    drugAndClinicalCandidates {
      count rows {
        maxClinicalStage
        drug { id name mechanismsOfAction { rows { mechanismOfAction } } }
        diseases { disease { id name } }
      }
    }
    interactions(sourceDatabase: string, page: { index: 0, size: 40 }) {
      count rows { score targetB { id approvedSymbol } }
    }
  }
}`;

export const target = (ensemblId: string) =>
  cached(`t:${ensemblId}`, () => ot<{ target: TargetInfo | null }>(TARGET_Q, { id: ensemblId }).then((d) => d.target));

export interface DiseaseInfo {
  id: string;
  name: string;
  description: string | null;
  therapeuticAreas: { id: string; name: string }[];
  associatedTargets: {
    count: number;
    rows: { score: number; target: { id: string; approvedSymbol: string; approvedName: string }; datatypeScores: Datatype[] }[];
  };
}

const DISEASE_Q = `query Disease($id: String!) {
  disease(efoId: $id) {
    id name description therapeuticAreas { id name }
    associatedTargets(page: { index: 0, size: 100 }) {
      count rows { score target { id approvedSymbol approvedName } datatypeScores { id score } }
    }
  }
}`;

export const disease = (efoId: string) =>
  cached(`d:${efoId}`, () => ot<{ disease: DiseaseInfo | null }>(DISEASE_Q, { id: efoId }).then((d) => d.disease));

const SEARCH_Q = `query Search($q: String!) {
  search(queryString: $q, entityNames: ["disease"], page: { index: 0, size: 6 }) { hits { id name } }
}`;

export const searchDiseases = (q: string) =>
  cached(`s:${q.toLowerCase()}`, () =>
    ot<{ search: { hits: { id: string; name: string }[] } }>(SEARCH_Q, { q }).then((d) => d.search.hits));

async function getJSON<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${new URL(url).host}: HTTP ${r.status}`);
  return r.json() as Promise<T>;
}

export const geneSummary = (entrez: string) =>
  cached(`mg:${entrez}`, () =>
    getJSON<{ summary?: string }>(`${MYGENE}/gene/${encodeURIComponent(entrez)}?fields=summary`).then((d) => d.summary ?? null));

export interface MyGeneHit { symbol: string; name: string; entrezgene?: string; ensembl?: { gene: string } | { gene: string }[] }

/** For genes outside the model vocabulary: resolve anything to a human gene. */
export const lookupHumanGene = (q: string) =>
  cached(`mq:${q.toUpperCase()}`, async () => {
    const qs = new URLSearchParams({ q, species: "human", fields: "symbol,name,entrezgene,ensembl.gene", size: "5" });
    const d = await getJSON<{ hits: MyGeneHit[] }>(`${MYGENE}/query?${qs}`);
    return d.hits.map((h) => ({
      symbol: h.symbol, name: h.name, entrez: h.entrezgene ? String(h.entrezgene) : "",
      ensembl: Array.isArray(h.ensembl) ? h.ensembl[0]?.gene ?? "" : h.ensembl?.gene ?? "",
    }));
  });

export const DATATYPE_LABEL: Record<string, string> = {
  genetic_association: "Genetic association",
  somatic_mutation: "Somatic mutation",
  known_drug: "Drugs",
  clinical: "Clinical",
  affected_pathway: "Pathways",
  rna_expression: "RNA expression",
  literature: "Literature",
  animal_model: "Animal model",
  genetic_literature: "Genetic literature",
};

export const datatypeLabel = (id: string) => DATATYPE_LABEL[id] ?? id.replace(/_/g, " ");

export const stageLabel = (s: string) =>
  s ? s.replace(/_/g, " ").toLowerCase().replace(/^\w/, (c) => c.toUpperCase()) : "–";
