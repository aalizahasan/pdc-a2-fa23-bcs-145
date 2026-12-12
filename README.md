# PDC Assignment 2 — Food-101 classifier: multi-GPU training, Docker serving, Jenkins retraining

**Student:** Syeda Aliza (FA23-BCS-145) · CSC334 Parallel and Distributed Computing · Fall 2026

A ResNet-50 (ImageNet-pretrained) is fine-tuned on Food-101 on a Kaggle **GPU T4 x2** notebook with
PyTorch **DistributedDataParallel** (one process per GPU, NCCL all-reduce of gradients). The model is
served by a FastAPI app in Docker on an AWS EC2 VM. A Jenkins Freestyle job retrains on Kaggle and
redeploys automatically whenever a new data batch is pushed to `data/`.

## Repository layout

| Path | What it is |
|---|---|
| `config/<roll>.json` | your personal split config (from the instructor's email) |
| `split.py` | the instructor's split script (Appendix A, unchanged) |
| `data/` | data batches pushed by the grader (`batch_01.csv`: `image_id,label`) |
| `kaggle/train.py` | Kaggle training script: first run and retrain, DDP on 2 GPUs |
| `kaggle/kernel-metadata.json` | Kaggle kernel settings (GPU, internet, dataset sources, T4 x2) |
| `app/` | FastAPI web app (`/accuracy`, `/predict`) |
| `Dockerfile` | CPU image that serves `model/model.pt` + `model/metrics.json` |
| `jenkins/build.sh` | the Jenkins "Execute shell" build step (retrain → gate → deploy) |
| `jenkins/job-config.xml` | the Jenkins job definition (SCM, webhook trigger, credentials, build step) |
| `scripts/vm-setup.sh` | VM first-boot script: Docker, Jenkins (jobs + security), Kaggle CLI |
| `scripts/setup_vm.sh` | manual alternative: installs the same tools on an existing VM |
| `scripts/first_run.sh` | Part-I: first training run on Kaggle + first deployment |
| `project.env` | roll number, Kaggle and Docker Hub usernames, app URL |

Names used (all derived from `project.env`):

| Thing | Name |
|---|---|
| GitHub repo | `pdc-a2-fa23-bcs-145` |
| Docker Hub repo | `<dockerhub-user>/fa23-bcs-145-food101` (tags `latest`, `build-N`) |
| Kaggle kernel | `<kaggle-user>/pdc-a2-fa23-bcs-145-train` |
| Kaggle data dataset (private) | `<kaggle-user>/pdc-a2-fa23-bcs-145-data` — split.py, config, latest batch |
| Kaggle checkpoint dataset (private) | `<kaggle-user>/pdc-a2-fa23-bcs-145-ckpt` — deployed model.pt + metrics.json |

## How it works

**Training (`kaggle/train.py`).** The script rebuilds your split on Kaggle with the same `split.py` and
config that are stored in the data dataset, so the Food-101 images are read directly from
`dansbecker/food-101` and never downloaded. It writes a worker script and starts it with `torchrun`
(multiprocessing `spawn` cannot import functions from a Kaggle session). Each GPU process gets its
own shard of the data (`DistributedSampler`), runs mixed-precision (AMP) forward/backward passes, and
DDP averages the gradients across both GPUs after every step. Test accuracy is computed in parallel too:
each process evaluates every second test image and the counts are combined with `all_reduce`.

* **First run** (checkpoint dataset has no `model.pt`): one epoch is timed on 1 GPU (for the speedup
  table, then discarded), then 18 epochs on 2 GPUs over all of `train.txt` (SGD + Nesterov, lr 0.04
  for a global batch of 128, warm-up + cosine decay, label smoothing 0.1). `gpus` and `train_minutes`
  in `metrics.json` describe this run.
* **Retrain** (checkpoint has a model and Jenkins passed a batch): load the model, train 5 epochs
  (lr 0.004) on the batch rows + 30,000 random `train.txt` images. The class is always taken from the
  `label` column. `gpus` and `train_minutes` are copied unchanged from the first run.

**Gate (`jenkins/build.sh`).** The new accuracy is compared with what the running app reports
(`curl $APP_URL/accuracy`, or 0 if the app is down). Only a strictly better model is uploaded to the
checkpoint dataset, built into a new image (`:latest` and `:build-$BUILD_NUMBER`), pushed and started
(`model deployed`). Otherwise nothing changes and the build still succeeds (`model rejected`).

Safety checks in the build script: it ignores a stale "complete" status from the previous Kaggle run,
it checks that the downloaded `metrics.json` has this build's `model_version`, and it embeds the batch
rows in the pushed `train.py` as a backup in case the new dataset version is not yet visible to the
kernel.

---

## Step-by-step setup

### 0. Accounts and files
1. **Kaggle**: phone-verify your account (needed for GPU and internet). Settings → API → *Create New
   Token* downloads `kaggle.json`.
2. **Docker Hub**: create a public repository `fa23-bcs-145-food101`, then Account settings →
   Personal access tokens → create a token with *Read & Write*.
3. **Config**: save the file from the instructor's email as `config/FA23-BCS-145.json` (keep the exact
   name and contents).
4. Edit `project.env` (set `KAGGLE_USER`, `DOCKERHUB_USER`), then run `bash scripts/configure.sh` (copies
   your Kaggle username into `kaggle/kernel-metadata.json`).
5. Create the GitHub repo **`pdc-a2-fa23-bcs-145`** (public is simplest; Jenkins can then clone it
   without a GitHub credential), push this folder to it, and add **qasimalik@gmail.com** as a
   collaborator (Settings → Collaborators).

### 1. The VM (Azure for Students, Ubuntu 24.04)
`scripts/vm-setup.sh` is a first-boot script (cloud-init custom data) that installs and configures
everything: 4 GB swap, Docker, Java 21, Jenkins LTS with the Git, GitHub and Credentials Binding
plugins, the Kaggle CLI, both Jenkins jobs, and Jenkins security (own user database, *Logged-in users can
do anything* + *Allow anonymous read access*). It shows its progress at `http://<vm-ip>:8081/`.

From the Azure portal's Cloud Shell (Bash):
```bash
curl -fsSL https://raw.githubusercontent.com/aalizahasan/pdc-a2-fa23-bcs-145/main/scripts/vm-setup.sh -o vm-setup.sh
az group create -n pdc-a2 -l eastus
az vm create -g pdc-a2 -n pdc-a2-fa23-bcs-145 --image Ubuntu2404 --size Standard_B2s \
  --admin-username azureuser --generate-ssh-keys --public-ip-sku Standard --custom-data vm-setup.sh
az vm open-port -g pdc-a2 -n pdc-a2-fa23-bcs-145 --port 8000,8080,8081 --priority 900
```

### 2. Jenkins account and keys (the only manual part)
1. Open `http://<vm-ip>:8080/signup` and create your Jenkins account (sign-up closes itself a minute later).
2. Manage Jenkins → Credentials → System → Global credentials → **Add Credentials**:
   * Kind *Secret text*, ID **`kaggle-token`**, secret = your Kaggle API token (Kaggle → Settings → API →
     Create New Token), or the whole text of `kaggle.json`.
   * Kind *Username with password*, ID **`dockerhub`**, username `aaaliza`, password = a Docker Hub access
     token with Read & Write.

### 3. Part-I runs by itself
Within a minute of both credentials existing, the VM starts the Jenkins job **`pdc-a2-first-run`**
(`scripts/first_run.sh`): it creates both private Kaggle datasets, runs the first training on Kaggle
(GPU T4 x2, about an hour), uploads the model to the checkpoint dataset, pushes
`aaaliza/fa23-bcs-145-food101:latest` and `:build-0`, and starts the app on port 8000.

The retraining job **`pdc-a2-fa23-bcs-145`** (`bash jenkins/build.sh`, definition in
`jenkins/job-config.xml`) is triggered by the GitHub webhook `http://<vm-ip>:8080/github-webhook/`.

### 4. Test the whole loop yourself
Make a small batch from your own `train.txt` (not from the reserved 10%) and push it:
```bash
python3 - <<'EOF'
import random
ids = open("train.txt").read().split()
rows = random.Random(1).sample(ids, 300)
open("data/batch_test.csv", "w").write("image_id,label\n" + "".join(f"{r},{r.split('/')[0]}\n" for r in rows))
EOF
git add data/batch_test.csv && git commit -m "test batch" && git push
```
A build starts within seconds of the push. Expect about 15–25 minutes in total; it ends with
`model deployed` or `model rejected`. Either outcome is fine as long as the app and Docker Hub agree with it.

### 5. Before submitting
* Keep the VM, Jenkins and the container running until grading is over.
* Report (≤ 6 pages, ≥ 8 screenshots, named `FA23-BCS-145.pdf`) with the sections **Architecture,
  Jenkins, Dockerfile, Console log, Speedup**.
* Fill in the Google form.

## Local testing that was done
The whole pipeline was exercised on a small fake Food-101 with the same folder layout: `split.py`,
first run and retrain with 2 DDP processes (gloo on CPU), `/predict` accuracy equal to the training-time
test accuracy, and `jenkins/build.sh` with stand-in `kaggle`/`docker` commands for these cases: no batch,
better model (deployed), worse/equal model (rejected), app down (deployed), and Kaggle error (build fails).
