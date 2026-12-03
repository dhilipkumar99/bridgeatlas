# BridgeAtlas

A static, open-source lookup site for genes and diseases. Researchers get **curated evidence** (Open Targets associations, drugs, STRING interactions, NCBI summaries) next to **precomputed views from NASA's [BridgeRNA](https://huggingface.co/nasa-compbio/NASA-BridgeRNA-Foundation-Model)** transcriptome foundation model. Every panel labels which kind of evidence it shows.

No backend. The model runs offline once. The site is static files plus browser calls to public APIs, so it can be hosted free on GitHub Pages.

**Live:** https://bridgeatlas.symnexus.co (Vercel) · https://dhilipkumar99.github.io/bridgeatlas/ (GitHub Pages)

> Independent project, not affiliated with or endorsed by NASA. Research use only: model outputs are hypotheses about co-expression structure. They are not causal, regulatory or clinical claims.

## What the model contributes

BridgeRNA is a masked-expression autoencoder (45.6M params, 15,165 genes, input log1p TPM). It contains no disease labels or interaction data, so it cannot be "queried". What it learned can be **probed**, and that is done offline:

| Panel | How it's computed | Cost |
|---|---|---|
| **Tissue predictability** | GTEx v8 median profiles for 54 tissues; genes split into 7 folds (~14% masked, close to the 15% training ratio); each gene predicted once *while hidden* | 7 passes / tissue |
| **Model-implied neighbors** | Final hidden state at each gene's *masked* position, per tissue, centered, concatenated over tissues; cosine kNN with a null calibrated on random pairs | free (from the same passes) |
| **In-silico masking** | `E[Y │ X seen] − E[Y │ X hidden]` for every target Y, always read at masked positions | 7 passes / source gene / tissue |

### Two design decisions, and why

1. **Effects are never read at visible positions.** The training loss (`training/masked_reconstruction.py` upstream) is MSE on masked positions only, so outputs at visible positions are unconstrained. The fold-masked ablation measures every effect in the regime the model was trained on. `precompute/tests/test_influence.py` checks the bookkeeping against a linear model with a closed-form answer.
2. **Neighbors come from contextual states, not `gene_embedding.weight`.** We tested the identity table first. Its best non-self cosines (~0.16) match the null 99.99th percentile, and the lists show no biology. It is a positional ID. The masked contextual states recover known programs: ISG15 → IFI35/OAS2/IRF7, CDK1 → TTK/CENPF/TOP2A, ALB → FGB/AHSG/APOA1, CD3E → CD2/LCK/ITK.

## Layout

```
precompute/            Python: pinned, hash-checked, resumable pipeline
  bridgeatlas/
    resources.py       model (HF revision + sha256), GTEx, HGNC; provenance.json
    genes.py           vocabulary -> HGNC identifiers/aliases (row i == tensor position i)
    contexts.py        GTEx tissue medians in model order (Ensembl-matched, mask for missing)
    influence.py       fold-masked baseline + ablation; one file per source gene
    neighbors.py       contextual-state kNN + null calibration
    export.py          static JSON artifact tree for the site
    hub.py             free private storage on the Hugging Face Hub (retries, parts, quota checks)
    batch.py           cut-off-proof sharded jobs: submit / work / status / merge / clean
    request.py         on-demand requests from the site: code -> model run -> result JSON
  notebooks/precompute_free_gpu.ipynb   the free Colab/Kaggle worker (bulk precompute)
  notebooks/bridgeatlas_request.ipynb   on-demand runs requested from the site
  scripts/package_for_colab.sh          code zip for the notebook
  scripts/rehearse_cloud.sh             end-to-end rehearsal of the notebook, on your machine
web/                   Vite + TypeScript, no framework, hash routing
  public/data/         generated artifacts (meta.json, genes.json, g/<i>.json)
```

## Build the data for $0 (Google Colab or Kaggle GPU + Hugging Face storage)

The model runs dense attention over 15,165 genes, ~4–6 s per forward pass on a laptop, so the heavy work runs on free notebook GPUs. Free notebooks stop without warning, so the precompute is never one long process. It is a set of small **shards** in a private Hugging Face repo that any number of sessions can work through. This is the job design of FluorocellAI's free-GPU pipeline, adapted.

| What | Where (free) | Why |
|---|---|---|
| GPU | **Colab** (T4) or **Kaggle** (T4 ×2 / P100, ~30 h/week, 12 h sessions) | the same notebook runs on both, at the same time if you like |
| Storage | **private Hugging Face dataset repos** (100 GB free) | job store, code zip and published site data survive every cut-off |

1. **Prepare and submit** (your computer, CPU only, a few minutes):
   ```bash
   cd precompute && uv sync --extra dev && uv run pytest -q
   export HF_TOKEN=hf_...                      # huggingface.co -> Settings -> Access Tokens (write)
   uv run bridgeatlas fetch && uv run bridgeatlas genes && uv run bridgeatlas contexts
   bash scripts/package_for_colab.sh
   uv run bridgeatlas push   --input dist/bridgeatlas_code.zip --output hf://datasets/<you>/bridgeatlas-data
   uv run bridgeatlas submit --kind baseline  --store hf://datasets/<you>/bridgeatlas-jobs
   uv run bridgeatlas submit --kind influence --context whole_blood --store hf://datasets/<you>/bridgeatlas-jobs
   ```
2. **Work**: open `precompute/notebooks/precompute_free_gpu.ipynb` on Colab or Kaggle, add `HF_TOKEN` as a platform secret, set `HF_USER`, then *Run all*.
   - Each session claims a shard, runs it, uploads the result in the same commit that releases its lease, and claims the next.
   - It stops cleanly before the platform's session limit. *Run all* again (any day, either platform) to continue.
   - A cut-off loses at most the shard in progress, a few GPU-minutes.
   - Two sessions never take the same shard: claims are compare-and-swap commits.
   - A dead session's lease expires, and a shard that keeps crashing is reported instead of retried forever.
3. **Publish**: the notebook's last cell merges every job, computes neighbors, exports, and uploads one archive. It works on partial jobs too, and the site says how much is computed. Then, on your computer:
   ```bash
   uv run bridgeatlas pull-site --input hf://datasets/<you>/bridgeatlas-data/site/bridgeatlas_site_data.tar.gz
   ```

**Budget.**
- **Baseline job** (all 54 tissues): ~380 passes, under an hour of free GPU. It gives the tissue panel and the neighbor table for every gene.
- **In-silico masking:** 7 passes per gene per tissue, about 106k for a full tissue, which means tens of free-GPU hours. Genes are queued most-expressed first, so partial runs are useful. `bridgeatlas status` reports measured minutes per shard and GPU-hours left.

**Rehearse before using GPU hours.** `bash scripts/rehearse_cloud.sh <hf_user>` runs the notebook's exact steps on your machine against separate `*-rehearsal` repos:
- run the pulled code
- submit a tiny job
- cut a session off mid-shard with SIGTERM: the shard must be released
- hit a time budget: the session must exit 3
- resume on a wiped "fresh machine"
- build, publish, pull back, and check STAT1's effects

`--local` runs the same rehearsal with a folder as the store and needs no account.

**Local alternative** (a capable machine): `bridgeatlas baseline --contexts all`, `neighbors`, `influence --context whole_blood --genes STAT1,IRF1`, `export`. These write the same files the jobs merge into.

## Run the model on demand from the site (free Colab GPU)

Gene and disease pages have a **Run masking** panel for any tissue. A website can't start Colab itself: Colab only runs code after a signed-in person presses Run. So the round trip is:

1. On the page, pick a tissue (and how many top associated genes, on disease pages), then **Copy** the request code.
2. Open `precompute/notebooks/bridgeatlas_request.ipynb` in Colab. On GitHub Pages builds the button opens it directly; locally it downloads, and you upload it via *File → Upload notebook*.
3. Choose the **T4 GPU**, paste the code into `REQUEST`, then *Run all*. The notebook installs the code from the public results repo, runs the model, and publishes `results/<id>.json` to the public dataset [`mortesilencio/bridgeatlas-results`](https://huggingface.co/datasets/mortesilencio/bridgeatlas-results).
4. The page checks every 20 s and renders the result when it appears. The `<id>` depends only on the tissue and the set of genes, so a result computed once loads instantly for every visitor.

Publishing needs an `HF_TOKEN` Colab secret with write access to that repo. Without one, the notebook downloads `<id>.json`, and **Load a result file** on the page shows it (remembered in that browser).

After changing the Python code, refresh the notebook's copy:
```bash
cd precompute && bash scripts/package_for_colab.sh
uv run bridgeatlas push --public --input dist/bridgeatlas_code.zip --output hf://datasets/mortesilencio/bridgeatlas-results/code
```
Set `VITE_RESULTS_REPO` (and optionally `VITE_COLAB_URL`) to point a build at a different results repo.

## Run the site

```bash
cd web
npm install
npm run dev      # http://localhost:5173
npm run build    # static output in web/dist
```

Every push to `main` deploys to both hosts: `.github/workflows/pages.yml` builds for GitHub Pages, and Vercel (configured by `vercel.json`, Git-connected) serves `bridgeatlas.symnexus.co`, whose DNS is a CNAME to `cname.vercel-dns.com`. Commit `web/public/data` after `pull-site`: CI doesn't run the model.

## Data sources and licenses

- **BridgeRNA** weights: Apache-2.0, NASA Ames (pinned commit `0e5349c`, weights sha256 `eaf4d2e4…`).
- **GTEx v8** median gene TPM: GTEx Portal open-access data.
- **HGNC** complete set: freely available; the hash used is recorded in `meta.json`.
- **Open Targets Platform**, **STRING** (via Open Targets), **MyGene.info**: queried live from the browser.

This repository's code is Apache-2.0.
