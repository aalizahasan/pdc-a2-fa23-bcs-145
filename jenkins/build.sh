#!/usr/bin/env bash
# Jenkins Freestyle "Execute shell" build step: retrain on Kaggle and redeploy when a new
# data batch is pushed. Credentials come from Jenkins (Credentials Binding):
#   KAGGLE_TOKEN     secret text  -> Kaggle API token (or KAGGLE_JSON secret file)
#   DOCKERHUB_LOGIN  username     } Docker Hub username + access token
#   DOCKERHUB_TOKEN  password     }
set -euo pipefail
cd "${WORKSPACE:-$(pwd)}"
source ./project.env

ROLL_LC=$(echo "$ROLL" | tr '[:upper:]' '[:lower:]')
DATA_DS="$KAGGLE_USER/pdc-a2-$ROLL_LC-data"
CKPT_DS="$KAGGLE_USER/pdc-a2-$ROLL_LC-ckpt"
KERNEL="$KAGGLE_USER/pdc-a2-$ROLL_LC-train"
IMAGE="$DOCKERHUB_USER/$ROLL_LC-food101"
MODEL_VERSION="build-$BUILD_NUMBER"
KAGGLE="${KAGGLE_BIN:-kaggle}"
# Kaggle CLI 2.2.x is missing its 'six' dependency, so use our own venv that includes it
if [[ -z "${KAGGLE_BIN:-}" ]]; then
  KV="${HOME:-/var/lib/jenkins}/.kaggle-venv"
  if [[ ! -x "$KV/bin/kaggle" ]] || ! "$KV/bin/python" -c "import six" 2>/dev/null; then
    python3 -m venv "$KV" && "$KV/bin/pip" install -q --upgrade pip kaggle six
  fi
  KAGGLE="$KV/bin/kaggle"
fi
POLL="${POLL_SECONDS:-30}"
STAGE="$PWD/.stage"

# Kaggle key from Jenkins Credentials: KAGGLE_TOKEN (secret text: an API token, or the text of
# kaggle.json) or KAGGLE_JSON (secret file kaggle.json)
export KAGGLE_CONFIG_DIR="$PWD/.kaggle-cfg"
rm -rf "$KAGGLE_CONFIG_DIR" && mkdir -p "$KAGGLE_CONFIG_DIR" && chmod 700 "$KAGGLE_CONFIG_DIR"
if [[ -n "${KAGGLE_TOKEN:-}" && "${KAGGLE_TOKEN}" == "{"* ]]; then
  printf '%s' "$KAGGLE_TOKEN" > "$KAGGLE_CONFIG_DIR/kaggle.json"
elif [[ -n "${KAGGLE_TOKEN:-}" ]]; then
  export KAGGLE_API_TOKEN="$KAGGLE_TOKEN"
else
  cp "$KAGGLE_JSON" "$KAGGLE_CONFIG_DIR/kaggle.json"
fi
[[ -f "$KAGGLE_CONFIG_DIR/kaggle.json" ]] && chmod 600 "$KAGGLE_CONFIG_DIR/kaggle.json"
trap 'rm -rf "$KAGGLE_CONFIG_DIR"' EXIT

echo "=== (1) Find the data batch added or changed by the latest commit ==="
git log -1 --oneline
if git rev-parse -q --verify HEAD~1 >/dev/null; then
  CHANGED=$(git diff --name-only HEAD~1 HEAD -- data/)
else
  CHANGED=$(git show --name-only --pretty=format: HEAD -- data/)
fi
echo "changed under data/: ${CHANGED:-<nothing>}"
BATCH_FILE=""
for f in $CHANGED; do
  if [[ "$f" =~ ^data/[^/]+\.csv$ && -f "$f" ]]; then BATCH_FILE="$f"; fi
done
if [[ -z "$BATCH_FILE" ]]; then
  echo "No new batch file in the latest commit - nothing to retrain. Stopping here."
  exit 0
fi
BATCH=$(basename "$BATCH_FILE" .csv)
echo "batch: $BATCH ($(($(wc -l < "$BATCH_FILE") - 1)) rows), new model version: $MODEL_VERSION"

rm -rf "$STAGE" && mkdir -p "$STAGE/data" "$STAGE/kaggle" "$STAGE/out" "$STAGE/ckpt"
cp "$BATCH_FILE" "$STAGE/data/$BATCH.csv"
cp split.py "$STAGE/data/split.py"
cp "$(ls config/*.json | head -1)" "$STAGE/data/pdc_split_config.json"
cat > "$STAGE/data/dataset-metadata.json" <<EOF
{"id": "$DATA_DS", "title": "pdc-a2-$ROLL_LC-data", "licenses": [{"name": "CC0-1.0"}]}
EOF
$KAGGLE datasets version -p "$STAGE/data" -m "$BATCH for $MODEL_VERSION"
sleep 20
# both input datasets must be ready, or Kaggle can leave the kernel stuck on "Starting"
for DS in "$DATA_DS" "$CKPT_DS"; do
  for i in $(seq 1 60); do
    STATUS=$($KAGGLE datasets status "$DS" | tail -1 | tr -d '[:space:]')
    echo "dataset $DS status: $STATUS"
    [[ "$STATUS" == "ready" ]] && break
    [[ "$STATUS" == "failed" ]] && { echo "Dataset version failed: $DS"; exit 1; }
    [[ $i -eq 60 ]] && { echo "Dataset $DS not ready after 15 minutes"; exit 1; }
    sleep 15
  done
done

echo "=== (2) Start the retraining on Kaggle (GPU T4 x2) ==="
cp kaggle/kernel-metadata.json "$STAGE/kaggle/"
# Pass this build's details to train.py (also embeds the batch rows as a fallback copy).
python3 - "$BATCH_FILE" "$BATCH" "$MODEL_VERSION" "$BUILD_NUMBER" "$STAGE/kaggle/train.py" <<'PY'
import base64, json, sys
csv_file, batch, version, build, out = sys.argv[1:]
info = {"batch": batch, "model_version": version, "build": int(build),
        "batch_csv_b64": base64.b64encode(open(csv_file, "rb").read()).decode()}
src = open("kaggle/train.py").read()
assert src.count("\nRUN_INFO = {}\n") == 1, "RUN_INFO placeholder not found in kaggle/train.py"
open(out, "w").write(src.replace("\nRUN_INFO = {}\n", "\nRUN_INFO = " + json.dumps(info) + "\n"))
PY
PUSH_OUT=$($KAGGLE kernels push -p "$STAGE/kaggle" --accelerator NvidiaTeslaT4 2>&1) || { echo "$PUSH_OUT"; exit 1; }
echo "$PUSH_OUT"
echo "$PUSH_OUT" | grep -qi "successfully pushed" || { echo "Kernel push failed"; exit 1; }
if echo "$PUSH_OUT" | grep -qi "not valid dataset sources"; then echo "Fix dataset_sources in kernel-metadata.json"; exit 1; fi

echo "=== (3) Wait for the Kaggle run to finish (40-minute timeout) ==="
START=$(date +%s); SEEN_ACTIVE=0
sleep "$POLL"
while true; do
  ELAPSED=$(( $(date +%s) - START ))
  STATUS=$($KAGGLE kernels status "$KERNEL" 2>&1 || true)
  echo "[$((ELAPSED / 60))m$((ELAPSED % 60))s] $STATUS"
  S=$(echo "$STATUS" | tr '[:upper:]' '[:lower:]')
  if [[ "$S" == *queued* || "$S" == *running* || "$S" == *new_script* ]]; then
    SEEN_ACTIVE=1
  elif [[ "$S" == *complete* ]]; then
    # right after a push the status can still show the previous run; trust "complete" only
    # once the new run was seen queued/running (or after 3 minutes)
    if [[ $SEEN_ACTIVE -eq 1 || $ELAPSED -gt 180 ]]; then break; fi
  elif [[ "$S" == *error* || "$S" == *cancel* ]]; then
    echo "Kaggle run failed"; exit 1
  fi
  if (( ELAPSED > 2400 )); then echo "Timeout: Kaggle run did not finish in 40 minutes"; exit 1; fi
  sleep "$POLL"
done

echo "=== (4) Download model.pt and metrics.json ==="
$KAGGLE kernels output "$KERNEL" -p "$STAGE/out"
ls -l "$STAGE/out"
[[ -s "$STAGE/out/model.pt" && -s "$STAGE/out/metrics.json" ]] || { echo "Kernel output is missing model.pt or metrics.json"; exit 1; }
cat "$STAGE/out/metrics.json"
OUT_VERSION=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["model_version"])' "$STAGE/out/metrics.json")
[[ "$OUT_VERSION" == "$MODEL_VERSION" ]] || { echo "Output is from $OUT_VERSION, expected $MODEL_VERSION"; exit 1; }

echo "=== Gate: compare with the model that is being served ==="
NEW_ACC=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["accuracy"])' "$STAGE/out/metrics.json")
CUR_ACC=$(curl -fsS --max-time 15 "$APP_URL/accuracy" 2>/dev/null \
          | python3 -c 'import json,sys;print(float(json.load(sys.stdin)["accuracy"]))' 2>/dev/null) || CUR_ACC=0
CUR_ACC=${CUR_ACC:-0}
echo "new accuracy: $NEW_ACC   running app accuracy: $CUR_ACC"

if python3 -c 'import sys;sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$NEW_ACC" "$CUR_ACC"; then
  echo "New model is better: deploying $MODEL_VERSION"
  cp "$STAGE/out/model.pt" "$STAGE/out/metrics.json" "$STAGE/ckpt/"
  cat > "$STAGE/ckpt/dataset-metadata.json" <<EOF
{"id": "$CKPT_DS", "title": "pdc-a2-$ROLL_LC-ckpt", "licenses": [{"name": "CC0-1.0"}]}
EOF
  $KAGGLE datasets version -p "$STAGE/ckpt" -m "$MODEL_VERSION ($BATCH) accuracy $NEW_ACC"

  mkdir -p model && cp "$STAGE/out/model.pt" "$STAGE/out/metrics.json" model/
  docker build -t "$IMAGE:latest" -t "$IMAGE:$MODEL_VERSION" .
  echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_LOGIN" --password-stdin
  docker push "$IMAGE:$MODEL_VERSION"
  docker push "$IMAGE:latest"
  docker logout

  docker rm -f "$CONTAINER_NAME" || true
  docker run -d --name "$CONTAINER_NAME" --restart always -p "$APP_PORT:8000" "$IMAGE:$MODEL_VERSION"
  for i in $(seq 1 60); do
    curl -fsS --max-time 5 "$APP_URL/accuracy" >/dev/null 2>&1 && break
    sleep 3
  done
  echo "app now reports: $(curl -fsS --max-time 10 "$APP_URL/accuracy")"
  echo "model deployed"
else
  echo "New model is not better ($NEW_ACC <= $CUR_ACC): keeping the running model and image"
  echo "model rejected"
fi
