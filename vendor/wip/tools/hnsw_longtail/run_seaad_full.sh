#!/usr/bin/env bash
# Full SEA-AD validation: patch ⊕ multi-entry with unified interfaces.
set -euo pipefail

ROOT=/home/lk/wip
TOOLS=$ROOT/tools/hnsw_longtail
BIN=$ROOT/cpp/build
OUT=$ROOT/outputs/seaad_full
RUN=$OUT/run
SEARCH=$OUT/search
LM=$OUT/landmarks

mkdir -p "$OUT" "$RUN" "$SEARCH" "$LM"

echo "==== [1/6] prepare embeddings ===="
if [[ ! -f $OUT/Z.npy ]]; then
  python3 "$TOOLS/prepare_seaad.py" --h5ad "$ROOT/SEA-AD.h5ad" --out_dir "$OUT"
else
  echo "skip prepare (Z.npy exists)"
fi

echo "==== [2/6] build HNSW + L0 patch (pipeline_bio) ===="
if [[ ! -f $RUN/patched.index ]]; then
  # --rerank_only_weak: full-scale friendly (bio SNN only on weak nodes)
  stdbuf -oL -eL "$BIN/pipeline_bio" \
    --z_npy "$OUT/Z.npy" \
    --out_dir "$RUN" \
    --k 32 --M 16 \
    --ef_construction 100 --ef_query 100 \
    --patch_mode bidir \
    --weak_q 0.8 \
    --rerank_only_weak \
    2>&1 | tee "$RUN/pipeline.log"
else
  echo "skip pipeline (patched.index exists)"
fi

echo "==== [3/6] landmarks ===="
if [[ ! -f $LM/landmarks_hybrid.npy ]]; then
  python3 "$TOOLS/build_landmarks.py" \
    --data_dir "$OUT" --run_dir "$RUN" --out_dir "$LM" --n 512
else
  echo "skip landmarks"
fi

echo "==== [4/6] sample queries ===="
Q=$SEARCH/query_ids.npy
if [[ ! -f $Q ]]; then
  python3 "$TOOLS/sample_queries.py" \
    --data_dir "$OUT" --run_dir "$RUN" --out "$Q" \
    --n_all 3000 --n_weak 2000 --n_rare 1500
else
  echo "skip queries"
fi

echo "==== [5/6] unified search matrix ===="
# (baseline|patched) × (single|adapt_density_m4|adapt_probe_m4|always_m4) × ef∈{16,32}
for INDEX_NAME in baseline patched; do
  if [[ $INDEX_NAME == baseline ]]; then
    INDEX=$RUN/hnsw.index
  else
    INDEX=$RUN/patched.index
  fi
  for EF in 16 32; do
    for RECIPE in single adapt_density_m4 adapt_probe_m4 always_m4; do
      PREF=$SEARCH/${INDEX_NAME}_${RECIPE}_ef${EF}
      if [[ -f ${PREF}_multi_neighbors.npy ]]; then
        echo "skip $PREF"
        continue
      fi
      python3 "$TOOLS/search_unified.py" \
        --bin "$BIN/hnsw_multi_entry_query" \
        --index "$INDEX" \
        --z_npy "$OUT/Z.npy" \
        --landmarks "$LM/landmarks_hybrid.npy" \
        --queries "$Q" \
        --out_prefix "$PREF" \
        --recipe "$RECIPE" \
        --k 15 --ef "$EF" \
        --threads 16 --warmup 1 --repeats 2
    done
  done
done

echo "==== [6/6] rich eval ===="
python3 "$TOOLS/eval_combined.py" \
  --data_dir "$OUT" \
  --run_dir "$RUN" \
  --search_dir "$SEARCH" \
  --out_json "$OUT/eval_combined.json" \
  --k 15

echo "DONE -> $OUT/eval_combined.json"
