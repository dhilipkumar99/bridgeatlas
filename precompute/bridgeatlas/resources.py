"""Pinned, hash-checked acquisition of every upstream input.

Everything the precompute reads comes through here, so provenance (URL, revision,
sha256, retrieval date) is recorded in one place and copied into meta.json.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODEL_REPO = "nasa-compbio/NASA-BridgeRNA-Foundation-Model"
# Initial weights commit, as pinned by the model card.
MODEL_REVISION = "0e5349c4fa6dd32ec3eead159a4f7c7a62cb7be1"
MODEL_SHA256 = "eaf4d2e4e46d7ce5f6d9c825f5fcdf92b56ba5e1cd5238a45c74b0c38869783f"
MODEL_FILES = ["model.pt", "config.json", "canonical_genes.csv", "preprocessing.json", "manifest.json"]

GTEX_MEDIAN_TPM_URL = (
    "https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/"
    "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"
)
# HGNC publishes a rolling snapshot; we record the hash we actually used.
HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Workspace:
    root: Path

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def model_dir(self) -> Path:
        return self.cache / "model"

    @property
    def gtex_path(self) -> Path:
        return self.cache / "gtex_v8_median_tpm.gct.gz"

    @property
    def hgnc_path(self) -> Path:
        return self.cache / "hgnc_complete_set.txt"

    @property
    def provenance_path(self) -> Path:
        return self.root / "provenance.json"

    def stage(self, name: str) -> Path:
        p = self.root / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def provenance(self) -> dict:
        if self.provenance_path.exists():
            return json.loads(self.provenance_path.read_text())
        return {}

    def record(self, key: str, value: dict) -> None:
        prov = self.provenance()
        prov[key] = value
        self.provenance_path.parent.mkdir(parents=True, exist_ok=True)
        self.provenance_path.write_text(json.dumps(prov, indent=2) + "\n")


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "bridgeatlas-precompute"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def fetch_model(ws: Workspace, local_bundle: Path | None = None) -> Path:
    """Materialise the pinned model bundle and verify the weights hash."""
    dest = ws.model_dir
    if not (dest / "model.pt").exists():
        if local_bundle is not None:
            dest.mkdir(parents=True, exist_ok=True)
            for name in MODEL_FILES:
                shutil.copy2(local_bundle / name, dest / name)
        else:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=MODEL_REPO, revision=MODEL_REVISION,
                allow_patterns=MODEL_FILES, local_dir=dest,
            )
    digest = sha256(dest / "model.pt")
    if digest != MODEL_SHA256:
        raise RuntimeError(f"model.pt sha256 mismatch: {digest} != {MODEL_SHA256}")
    ws.record("model", {"repo": MODEL_REPO, "revision": MODEL_REVISION, "sha256": digest})
    return dest


def fetch_url(ws: Workspace, key: str, url: str, dest: Path, local: Path | None = None) -> Path:
    if not dest.exists():
        if local is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, dest)
        else:
            _download(url, dest)
    prev = ws.provenance().get(key, {})
    digest = sha256(dest)
    retrieved = prev.get("retrieved") if prev.get("sha256") == digest else dt.date.today().isoformat()
    ws.record(key, {"url": url, "sha256": digest, "retrieved": retrieved})
    return dest


def fetch_all(ws: Workspace, local_model: Path | None = None,
              local_gtex: Path | None = None, local_hgnc: Path | None = None) -> None:
    fetch_model(ws, local_model)
    fetch_url(ws, "gtex", GTEX_MEDIAN_TPM_URL, ws.gtex_path, local_gtex)
    fetch_url(ws, "hgnc", HGNC_URL, ws.hgnc_path, local_hgnc)


def load_model(ws: Workspace, device: str):
    from bridgerna import from_pretrained

    return from_pretrained(str(ws.model_dir), device=device)
