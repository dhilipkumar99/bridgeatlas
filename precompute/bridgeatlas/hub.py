"""Free cloud storage on the Hugging Face Hub (private repos: 100 GB free).

Adapted from FluorocellAI's `common/hub.py`, the storage layer behind its free Colab/Kaggle notebooks.

URIs look like:
    hf://<owner>/<repo>[/path]             model repo
    hf://datasets/<owner>/<repo>[/path]    dataset repo (code zip, job store, site bundle)
Repos are created **private** automatically, except the results repo that the website reads (`push --public`,
`request --publish`), which must be public for browsers to fetch from it. The token comes from HF_TOKEN (Colab: Secrets panel; Kaggle: Add-ons >
Secrets; locally: `hf auth login` or `export HF_TOKEN=...`). Never put tokens in notebooks or code.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

log = logging.getLogger("bridgeatlas.hub")

PART_BYTES = 500 * 1024 * 1024
FREE_PRIVATE_GB = 100


def is_hub(uri: str | None) -> bool:
    return bool(uri) and str(uri).startswith("hf://")


def parse(uri: str) -> tuple[str, str, str]:
    """hf://[datasets/]owner/repo[/path] -> (repo_type, repo_id, path_in_repo)."""
    rest = uri[len("hf://"):].strip("/")
    repo_type = "model"
    if rest.startswith(("datasets/", "dataset/")):
        repo_type, rest = "dataset", rest.split("/", 1)[1]
    elif rest.startswith(("spaces/", "space/")):
        repo_type, rest = "space", rest.split("/", 1)[1]
    parts = rest.split("/")
    if len(parts) < 2:
        raise ValueError(f"Bad hub URI {uri!r}; expected hf://[datasets/]owner/repo[/path]")
    return repo_type, "/".join(parts[:2]), "/".join(parts[2:])


def _retry(fn, what: str, attempts: int = 6, base_delay: float = 10.0):
    """Run fn() with exponential backoff. Hub storage dedupes chunks, so a retry resumes instead of re-sending."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            permanent = (isinstance(exc, FileNotFoundError) or status in (401, 403, 404) or type(exc).__name__ in
                         ("EntryNotFoundError", "RemoteEntryNotFoundError", "RepositoryNotFoundError", "GatedRepoError",
                          "Conflict"))
            if i == attempts - 1 or permanent:  # missing files and auth errors never fix themselves
                raise
            delay = base_delay * 2 ** i
            log.warning(f"{what} failed ({type(exc).__name__}: {str(exc)[:120]}); retry {i + 1}/{attempts - 1} in {delay:.0f}s")
            time.sleep(delay)


def _api():
    from huggingface_hub import HfApi

    return HfApi(token=os.getenv("HF_TOKEN") or None)


def ensure_repo(repo_type: str, repo_id: str, private: bool = True) -> None:
    """Create the repo if missing. Never changes the visibility of an existing repo."""
    _api().create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)


def is_private(uri: str) -> bool | None:
    """True/False for an existing repo, None if it does not exist (or this token cannot see it)."""
    repo_type, repo_id, _ = parse(uri)
    try:
        return bool(_api().repo_info(repo_id, repo_type=repo_type).private)
    except Exception:
        return None


def push_file(local_file: str | Path, uri: str, squash: bool = False, private: bool = True) -> str:
    """Upload one file. A URI ending in '/' (or naming only the repo) keeps the local file name."""
    repo_type, repo_id, path = parse(uri)
    api = _api()
    ensure_repo(repo_type, repo_id, private=private)
    target = path if path and not uri.endswith("/") else f"{path.rstrip('/')}/{Path(local_file).name}".lstrip("/")
    _retry(lambda: api.upload_file(path_or_fileobj=str(local_file), path_in_repo=target, repo_id=repo_id,
                                   repo_type=repo_type, commit_message=f"upload {target}"), f"upload {local_file}")
    if squash:
        _squash(api, repo_type, repo_id)
    log.info(f"Uploaded {local_file} -> hf://{'datasets/' if repo_type == 'dataset' else ''}{repo_id}/{target}")
    return target


def push_file_in_parts(local_file: str | Path, uri: str, part_bytes: int = PART_BYTES) -> int:
    """Upload a large file as <name>.part000, .part001, ... Each part is its own commit, so a dropped connection only
    costs the current part. Parts already on the Hub with the same content are skipped (resumable across runs)."""
    local_file = Path(local_file)
    repo_type, repo_id, path = parse(uri)
    api = _api()
    ensure_repo(repo_type, repo_id)
    prefix = f"{path.strip('/')}/" if path else ""
    have = {}
    for sib in api.repo_info(repo_id, repo_type=repo_type, files_metadata=True).siblings:
        lfs = getattr(sib, "lfs", None)
        have[sib.rfilename] = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
    size = local_file.stat().st_size
    n = max(1, (size + part_bytes - 1) // part_bytes)
    with open(local_file, "rb") as f, tempfile.TemporaryDirectory() as tmp:
        for i in range(n):
            name = f"{prefix}{local_file.name}.part{i:03d}"
            f.seek(i * part_bytes)
            data = f.read(part_bytes)
            if have.get(name) and have[name] == hashlib.sha256(data).hexdigest():
                log.info(f"part {i + 1}/{n} already uploaded (same content)")
                continue
            part = Path(tmp) / f"part{i:03d}"
            part.write_bytes(data)
            del data
            _retry(lambda: api.upload_file(path_or_fileobj=str(part), path_in_repo=name, repo_id=repo_id,
                                           repo_type=repo_type, commit_message=f"upload {name}"), f"upload part {i + 1}/{n}")
            part.unlink()
            log.info(f"part {i + 1}/{n} uploaded")
    stale = [k for k in have if k.startswith(f"{prefix}{local_file.name}.part") and k[-3:].isdigit() and int(k[-3:]) >= n]
    if stale:
        _retry(lambda: api.delete_files(repo_id=repo_id, repo_type=repo_type, delete_patterns=stale,
                                        commit_message="remove stale parts"), "delete stale parts")
    manifest = {"file": local_file.name, "size": size, "parts": n, "part_bytes": part_bytes}
    with tempfile.TemporaryDirectory() as tmp:
        mpath = Path(tmp) / f"{local_file.name}.parts.json"
        mpath.write_text(json.dumps(manifest))
        _retry(lambda: api.upload_file(path_or_fileobj=str(mpath), path_in_repo=f"{prefix}{mpath.name}", repo_id=repo_id,
                                       repo_type=repo_type, commit_message="parts manifest"), "upload manifest")
    _squash(api, repo_type, repo_id)  # a re-published bundle must not keep the old one on the quota
    return n


def pull_file(uri: str, local_dir: str | Path) -> Path:
    from huggingface_hub import hf_hub_download

    repo_type, repo_id, path = parse(uri)
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    p = _retry(lambda: hf_hub_download(repo_id, path, repo_type=repo_type, local_dir=str(local_dir),
                                       token=os.getenv("HF_TOKEN") or None), f"download {uri}")
    return Path(p)


def pull_file_or_parts(uri: str, local_dir: str | Path) -> Path:
    """Download <uri>; if the Hub holds it as parts (<name>.parts.json), download and join them."""
    try:
        manifest = json.loads(pull_file(f"{uri}.parts.json", local_dir).read_text())
    except Exception:
        return pull_file(uri, local_dir)
    target = Path(local_dir) / manifest["file"]
    with open(target, "wb") as out:
        for i in range(manifest["parts"]):
            part = pull_file(f"{uri}.part{i:03d}", local_dir)
            with open(part, "rb") as f:
                shutil.copyfileobj(f, out, 16 << 20)
            part.unlink()
    if target.stat().st_size != manifest["size"]:
        raise IOError(f"joined size {target.stat().st_size} != expected {manifest['size']}")
    return target


def _squash(api, repo_type: str, repo_id: str) -> None:
    try:
        api.super_squash_history(repo_id=repo_id, repo_type=repo_type, commit_message="squash: keep latest only")
    except Exception as exc:  # squashing is an optimisation; never fail a run over it
        log.debug(f"squash skipped: {exc}")
        return
    purge_orphans(repo_type, repo_id, api=api)


def orphan_lfs_files(repo_type: str, repo_id: str, api=None) -> list:
    """Large-file objects still stored (and counted against the private quota) though no current file uses them.
    Squashing history alone does not free them."""
    api = api or _api()
    keep: set[str] = set()
    refs = api.list_repo_refs(repo_id, repo_type=repo_type)
    for ref in [b.name for b in refs.branches] + [t.name for t in refs.tags]:
        for sib in api.repo_info(repo_id, repo_type=repo_type, revision=ref, files_metadata=True).siblings or []:
            lfs = getattr(sib, "lfs", None)
            sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
            if sha:
                keep.add(sha)
    return [f for f in api.list_lfs_files(repo_id, repo_type=repo_type) if f.file_oid not in keep]


def purge_orphans(repo_type: str, repo_id: str, api=None) -> int:
    try:
        api = api or _api()
        orphans = orphan_lfs_files(repo_type, repo_id, api)
        if not orphans:
            return 0
        freed = sum(f.size for f in orphans)
        api.permanently_delete_lfs_files(repo_id, orphans, repo_type=repo_type, rewrite_history=False)
        log.info(f"Freed {freed / 1e9:.2f} GB of superseded files in {repo_id}")
        return freed
    except Exception as exc:
        log.warning(f"Could not free old files in {repo_id}: {type(exc).__name__}: {str(exc)[:160]}")
        return 0


def private_storage_used(owner: str, api=None) -> int:
    """Bytes of large files stored across all of `owner`'s private repos (what the free quota counts)."""
    api = api or _api()
    total = 0
    for rt, lister in (("model", api.list_models), ("dataset", api.list_datasets), ("space", api.list_spaces)):
        for r in lister(author=owner):
            if getattr(r, "private", True):
                total += sum(f.size for f in api.list_lfs_files(r.id, repo_type=rt))
    return total


def check_writable(uri: str, min_free_gb: float = 2.0) -> None:
    """Before spending GPU hours: the token can write here and the free quota has room. Stops with a clear message."""
    import platform

    repo_type, repo_id, path = parse(uri)
    purge_orphans(repo_type, repo_id) if _repo_exists(repo_type, repo_id) else None
    try:
        used = private_storage_used(repo_id.split("/")[0])
        free = FREE_PRIVATE_GB - used / 1e9
        log.info(f"Hub private storage: {used / 1e9:.1f} of {FREE_PRIVATE_GB} GB used")
        if free < min_free_gb:
            raise SystemExit(f"Only {free:.1f} GB of free Hugging Face private storage left; results could not be saved.")
    except SystemExit:
        raise
    except Exception as exc:
        log.warning(f"Could not measure Hub storage use ({type(exc).__name__}); continuing")
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "last_session.json"
        f.write_text(json.dumps({"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": platform.node()}))
        try:
            push_file(f, f"{uri.rstrip('/')}/last_session.json")
        except Exception as exc:
            raise SystemExit(f"Cannot write to {uri} ({type(exc).__name__}: {str(exc)[:200]}).\n"
                             "Results would be lost. Give the HF_TOKEN secret WRITE access, then run again.") from exc


def _repo_exists(repo_type: str, repo_id: str) -> bool:
    try:
        _api().repo_info(repo_id, repo_type=repo_type)
        return True
    except Exception:
        return False
