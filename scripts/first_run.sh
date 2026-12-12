#!/usr/bin/env bash
# Part-I, run once on the VM (as the ubuntu user, after scripts/setup_vm.sh):
#   1. create the private Kaggle datasets  <user>/pdc-a2-<roll>-data  and  <user>/pdc-a2-<roll>-ckpt
#   2. run the first training on Kaggle (GPU T4 x2, ~1 hour) and download model.pt + metrics.json
#   3. upload the model to the checkpoint dataset (so later Jenkins builds retrain from it)
#   4. build the Docker image, push :latest and :build-0, start the container
# Needs ~/.kaggle/kaggle.json and `docker login` done first, or runs as the Jenkins job
# pdc-a2-first-run, which passes KAGGLE_TOKEN, DOCKERHUB_LOGIN and DOCKERHUB_TOKEN.
set -euo pipefail
cd "$(dirname "$0")/.."
source ./project.env
ROLL_LC=$(echo "$ROLL" | tr '[:upper:]' '[:lower:]')
DATA_DS="$KAGGLE_USER/pdc-a2-$ROLL_LC-data"
CKPT_DS="$KAGGLE_USER/pdc-a2-$ROLL_LC-ckpt"
KERNEL="$KAGGLE_USER/pdc-a2-$ROLL_LC-train"
IMAGE="$DOCKERHUB_USER/$ROLL_LC-food101"
KAGGLE="${KAGGLE_BIN:-kaggle}"
# Kaggle CLI 2.2.x is missing its 'six' dependency, so use our own venv that includes it
if [[ -z "${KAGGLE_BIN:-}" ]]; then
  KV="${HOME:-/var/lib/jenkins}/.kaggle-venv"
  if [[ ! -x "$KV/bin/kaggle" ]] || ! "$KV/bin/python" -c "import six" 2>/dev/null; then
    python3 -m venv "$KV" && "$KV/bin/pip" install -q --upgrade pip kaggle six
  fi
  KAGGLE="$KV/bin/kaggle"
fi
STAGE="$PWD/.stage-first"
# When run as a Jenkins job, take the keys from Jenkins Credentials (same as jenkins/build.sh)
if [[ -n "${KAGGLE_TOKEN:-}" ]]; then
  export KAGGLE_CONFIG_DIR="$PWD/.kaggle-cfg"
  rm -rf "$KAGGLE_CONFIG_DIR" && mkdir -p "$KAGGLE_CONFIG_DIR" && chmod 700 "$KAGGLE_CONFIG_DIR"
  if [[ "$KAGGLE_TOKEN" == "{"* ]]; then
    printf '%s' "$KAGGLE_TOKEN" > "$KAGGLE_CONFIG_DIR/kaggle.json" && chmod 600 "$KAGGLE_CONFIG_DIR/kaggle.json"
  else
    export KAGGLE_API_TOKEN="$KAGGLE_TOKEN"
  fi
  trap 'rm -rf "$KAGGLE_CONFIG_DIR"' EXIT
fi
if [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
  echo "$DOCKERHUB_TOKEN" | docker login -u "${DOCKERHUB_LOGIN:-$DOCKERHUB_USER}" --password-stdin
fi
[[ "$KAGGLE_USER" != YOUR_* && "$DOCKERHUB_USER" != YOUR_* ]] || { echo "Fill in project.env and run scripts/configure.sh first"; exit 1; }
ls config/*.json >/dev/null 2>&1 || { echo "Put your config/<roll>.json (from the email) in config/ first"; exit 1; }

rm -rf "$STAGE" && mkdir -p "$STAGE/data" "$STAGE/ckpt" "$STAGE/out"

make_or_version() {   # $1 = folder, $2 = dataset id, $3 = message
  if $KAGGLE datasets status "$2" >/dev/null 2>&1; then
    $KAGGLE datasets version -p "$1" -m "$3"
  else
    $KAGGLE datasets create -p "$1"          # private by default
  fi
}
wait_ready() {
  sleep 20
  for i in $(seq 1 60); do
    s=$($KAGGLE datasets status "$1" | tail -1 | tr -d '[:space:]'); echo "$1: $s"
    [[ "$s" == ready ]] && return 0
    sleep 15
  done
  echo "$1 not ready"; exit 1
}

echo "=== 1. Kaggle datasets ==="
cp split.py "$STAGE/data/"
cp "$(ls config/*.json | head -1)" "$STAGE/data/pdc_split_config.json"
echo '{"id": "'"$DATA_DS"'", "title": "pdc-a2-'"$ROLL_LC"'-data", "licenses": [{"name": "CC0-1.0"}]}' > "$STAGE/data/dataset-metadata.json"
make_or_version "$STAGE/data" "$DATA_DS" "split config"
if ! $KAGGLE datasets status "$CKPT_DS" >/dev/null 2>&1; then
  echo "No model yet - train.py does the first run while this dataset has no model.pt" > "$STAGE/ckpt/README.txt"
  echo '{"id": "'"$CKPT_DS"'", "title": "pdc-a2-'"$ROLL_LC"'-ckpt", "licenses": [{"name": "CC0-1.0"}]}' > "$STAGE/ckpt/dataset-metadata.json"
  $KAGGLE datasets create -p "$STAGE/ckpt"
fi
wait_ready "$DATA_DS"; wait_ready "$CKPT_DS"

echo "=== 2. First training run on Kaggle (T4 x2) ==="
mkdir -p "$STAGE/kaggle" && cp kaggle/kernel-metadata.json "$STAGE/kaggle/"
# force first-run mode even if the checkpoint dataset already holds a model (re-running this script)
python3 - <<'PY' > "$STAGE/kaggle/train.py"
src = open("kaggle/train.py").read()
assert src.count("\nRUN_INFO = {}\n") == 1
print(src.replace("\nRUN_INFO = {}\n", '\nRUN_INFO = {"force_first": True, "model_version": "build-0"}\n'), end="")
PY
$KAGGLE kernels push -p "$STAGE/kaggle" --accelerator NvidiaTeslaT4
START=$(date +%s); SEEN=0; sleep 60
while true; do
  E=$(( $(date +%s) - START )); S=$($KAGGLE kernels status "$KERNEL" 2>&1 || true)
  echo "[$((E / 60))m] $S"; L=$(echo "$S" | tr '[:upper:]' '[:lower:]')
  if [[ "$L" == *queued* || "$L" == *running* ]]; then SEEN=1
  elif [[ "$L" == *complete* && ( $SEEN -eq 1 || $E -gt 300 ) ]]; then break
  elif [[ "$L" == *error* || "$L" == *cancel* ]]; then echo "Run failed - open the kernel log on Kaggle"; exit 1; fi
  (( E > 9000 )) && { echo "Still running after 150 min"; exit 1; }
  sleep 60
done
$KAGGLE kernels output "$KERNEL" -p "$STAGE/out"
cat "$STAGE/out/metrics.json"

echo "=== 3. Save the model in the checkpoint dataset ==="
rm -f "$STAGE/ckpt/README.txt"
cp "$STAGE/out/model.pt" "$STAGE/out/metrics.json" "$STAGE/ckpt/"
echo '{"id": "'"$CKPT_DS"'", "title": "pdc-a2-'"$ROLL_LC"'-ckpt", "licenses": [{"name": "CC0-1.0"}]}' > "$STAGE/ckpt/dataset-metadata.json"
$KAGGLE datasets version -p "$STAGE/ckpt" -m "build-0 (first run)"

echo "=== 4. Docker image + container ==="
mkdir -p model && cp "$STAGE/out/model.pt" "$STAGE/out/metrics.json" model/
docker build -t "$IMAGE:latest" -t "$IMAGE:build-0" .
docker push "$IMAGE:build-0"
docker push "$IMAGE:latest"
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
docker run -d --name "$CONTAINER_NAME" --restart always -p "$APP_PORT:8000" "$IMAGE:build-0"
for i in $(seq 1 40); do curl -fsS "$APP_URL/accuracy" && break; sleep 3; done
echo; echo "Part-I done. Public URL: http://$(curl -fsS --max-time 3 https://checkip.amazonaws.com 2>/dev/null || echo '<vm-ip>'):$APP_PORT/accuracy"
