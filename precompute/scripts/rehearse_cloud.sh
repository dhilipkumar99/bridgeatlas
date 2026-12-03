#!/usr/bin/env bash
# Rehearse notebooks/precompute_free_gpu.ipynb end to end on this machine BEFORE spending free-GPU hours:
#   code zip -> run the PULLED copy, submit tiny jobs, a session cut off mid-shard (SIGTERM) must release its shard,
#   a session that hits its time budget must stop cleanly (exit 3), a "fresh machine" must resume and finish,
#   build + publish the site data, pull it back, and check it.
#
# Usage:
#   bash scripts/rehearse_cloud.sh <hf_user> [workdir]   # against the real Hub (needs `hf auth login` / HF_TOKEN);
#                                                        # uses separate *-rehearsal repos, never the real ones
#   bash scripts/rehearse_cloud.sh --local [workdir]     # same steps with a local folder as the store (no account)
# Costs ~5 minutes of model time (1 tissue baseline + 2 genes) on CPU, MPS or CUDA.
set -euo pipefail
MODE=${1:?usage: rehearse_cloud.sh <hf_user>|--local [workdir]}
BASE=${2:-$(mktemp -d)/rehearsal}
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="$HERE/.venv/bin/python"
mkdir -p "$BASE" && cd "$BASE"
if [ "$MODE" = "--local" ]; then
  JOBS="$BASE/store/jobs"; DATA=""
else
  JOBS="hf://datasets/${MODE}/bridgeatlas-jobs-rehearsal"; DATA="hf://datasets/${MODE}/bridgeatlas-data-rehearsal"
fi
CLI() { "$PY" -m bridgeatlas.cli --work "$BASE/work" "$@"; }

echo "== 1/7 code zip -> run the pulled copy, not this checkout"
bash "$HERE/scripts/package_for_colab.sh" >/dev/null
if [ -n "$DATA" ]; then
  (cd "$HERE" && "$PY" -m bridgeatlas.cli push --input dist/bridgeatlas_code.zip --output "$DATA")
  "$PY" -c "
from huggingface_hub import hf_hub_download; import zipfile, sys
z = hf_hub_download('${DATA#hf://datasets/}', 'bridgeatlas_code.zip', repo_type='dataset', local_dir='$BASE/dl')
zipfile.ZipFile(z).extractall('$BASE/code')"
else
  rm -rf "$BASE/code" && mkdir -p "$BASE/code" && (cd "$BASE/code" && unzip -q "$HERE/dist/bridgeatlas_code.zip")
fi
export PYTHONPATH="$BASE/code"
"$PY" -c "import bridgeatlas, sys; p = bridgeatlas.__file__; assert p.startswith('$BASE'), p; print('   code OK:', p)"

echo "== 2/7 prepare + submit tiny jobs (1 tissue baseline; 2 genes in one shard)"
mkdir -p "$BASE/work"
# reuse this checkout's downloads when present (same pinned files, verified by hash), else fetch
if [ -f "$HERE/.work/cache/model/model.pt" ]; then
  mkdir -p "$BASE/work/cache" && cp -R "$HERE/.work/cache/." "$BASE/work/cache/"
fi
CLI fetch >/dev/null && CLI genes >/dev/null && CLI contexts
CLI submit --kind baseline --contexts whole_blood --store "$JOBS"
IJOB=$(CLI submit --kind influence --context whole_blood --genes STAT1,IRF1 --shard-size 2 --store "$JOBS" | tail -1 | "$PY" -c "import json,sys; print(json.load(sys.stdin)['job'])")
CLI status --store "$JOBS" | "$PY" -c "import json,sys; s=json.load(sys.stdin); assert sum(j['shards'] for j in s)==2, s; print('   2 shards waiting')"

echo "== 3/7 session 1 is cut off mid-shard (SIGTERM, like a Colab disconnect): its shard must be released"
# started directly (not through the CLI function) so that $! is the worker itself, as on Colab/Kaggle
"$PY" -m bridgeatlas.cli --work "$BASE/work" work --store "$JOBS" --job "$IJOB" --workdir "$BASE/w1" > "$BASE/session1.log" 2>&1 &
PID=$!
until grep -q "units (attempt" "$BASE/session1.log" 2>/dev/null; do sleep 1; kill -0 $PID 2>/dev/null || break; done
sleep 3; kill -TERM $PID || true   # lands while gene 1 of 2 is running
set +e; wait $PID; RC=$?; set -e
grep -q "releasing the shard" "$BASE/session1.log" || { echo "FAIL: no clean release"; tail -20 "$BASE/session1.log"; exit 1; }
[ "$RC" = 3 ] || { echo "FAIL: exit code $RC, expected 3 (stopped with work left)"; exit 1; }
CLI status --store "$JOBS" | "$PY" -c "import json,sys; s=json.load(sys.stdin); assert all(j['running']==0 for j in s), s; print('   released; nothing running')"

echo "== 4/7 session 2 hits its time budget: finishes one shard, does not start another, exits 3"
CLI work --store "$JOBS" --workdir "$BASE/w2" --max-minutes 0.01 > "$BASE/session2.log" 2>&1 && RC=0 || RC=$?
[ "$RC" = 3 ] && grep -q "time budget" "$BASE/session2.log" || { echo "FAIL: budget stop (rc=$RC)"; tail -20 "$BASE/session2.log"; exit 1; }
echo "   stopped cleanly after $(grep -c ': done in' "$BASE/session2.log") shard"

echo "== 5/7 session 3 on a 'fresh machine' (nothing local) resumes from the store and finishes"
rm -rf "$BASE/w1" "$BASE/w2" "$BASE/work/influence"
CLI work --store "$JOBS" --workdir "$BASE/w3" > "$BASE/session3.log" 2>&1 || { echo "FAIL: session 3"; tail -20 "$BASE/session3.log"; exit 1; }
CLI status --store "$JOBS" | "$PY" -c "import json,sys; s=json.load(sys.stdin); assert all(j['done']==j['shards'] for j in s), s; print('   all shards done:', [(j['job'], j['minutes_per_shard']) for j in s])"

echo "== 6/7 build the site data from the store (on a fresh workspace) and publish"
rm -rf "$BASE/work/influence" "$BASE/work/neighbors"
if [ -n "$DATA" ]; then
  CLI build-site --store "$JOBS" --out "$BASE/site_data" --publish "$DATA/site"
  echo "== 7/7 pull the published site data like your computer would"
  mkdir -p "$BASE/web_public" && CLI pull-site --input "$DATA/site/bridgeatlas_site_data.tar.gz" --output "$BASE/web_public/data"
  OUT="$BASE/web_public/data"
else
  CLI build-site --store "$JOBS" --out "$BASE/site_data"
  echo "== 7/7 (local mode: nothing to publish)"
  OUT="$BASE/site_data"
fi
"$PY" - "$OUT" <<'EOF'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1]); m = json.loads((out / "meta.json").read_text())
wb = next(c for c in m["contexts"] if c["key"] == "whole_blood")
assert wb["baseline"] and wb["influence"]["sources"] == 2, wb
genes = json.loads((out / "genes.json").read_text())["rows"]
stat1 = [r[0] for r in genes].index("STAT1")
g = json.loads((out / "g" / f"{stat1}.json").read_text())
assert g["inf"]["whole_blood"]["out"], "STAT1 has no effects"
top = [genes[j][0] for j, _ in g["inf"]["whole_blood"]["out"][:6]]
print("   site data OK:", len(list((out / "g").glob("*.json"))), "gene files; STAT1 top effects in whole blood:", top)
EOF
echo "REHEARSAL PASSED (workdir: $BASE; store: $JOBS${DATA:+; data: $DATA})"
