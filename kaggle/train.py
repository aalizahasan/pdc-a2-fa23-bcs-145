"""Food-101 classifier training for PDC Assignment 2 (runs as a Kaggle script on GPU T4 x2).

Two cases, chosen automatically:
  * First run  - the checkpoint dataset has no model.pt yet. Fine-tune an ImageNet-pretrained
                 ResNet-50 on all of train.txt for EPOCHS_FIRST epochs. Before that, one epoch is
                 timed on 1 GPU so the report can show the 1-GPU vs 2-GPU speedup.
  * Retrain    - the checkpoint dataset has a model.pt and Jenkins passed a batch. Load that model
                 and train EPOCHS_RETRAIN more epochs on the batch rows + 30,000 random train.txt images.
Both cases finish by measuring top-1 accuracy on test.txt and writing model.pt + metrics.json
to /kaggle/working, where `kaggle kernels output` picks them up.

Parallelism: PyTorch DistributedDataParallel, one process per GPU (NCCL). The worker code is
written to a file and started with torchrun, because multiprocessing "spawn" cannot import
functions from a Kaggle notebook/script session.
"""
import base64, csv, importlib.util, io, json, os, random, subprocess, sys, time
from pathlib import Path

# Jenkins replaces this one line with the build's details (model_version, batch name, batch rows).
# Leave it as {} for the first (Part-I) run.
RUN_INFO = {}

STUDENT_ID = "FA23-BCS-145"
EPOCHS_FIRST = int(os.environ.get("PDC_EPOCHS_FIRST", 18))
EPOCHS_RETRAIN = int(os.environ.get("PDC_EPOCHS_RETRAIN", 5))
RETRAIN_EXTRA = int(os.environ.get("PDC_RETRAIN_EXTRA", 30000))
BATCH_PER_GPU = int(os.environ.get("PDC_BATCH_PER_GPU", 64))
LR_FIRST = 0.04            # for a global batch of 128 (64 per GPU x 2 GPUs)
LR_RETRAIN = 0.004
BENCH_1GPU = os.environ.get("PDC_BENCH_1GPU", "1") == "1"
INPUT = Path(os.environ.get("PDC_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("PDC_WORK", "/kaggle/working"))

WORKER = r'''
import json, math, os, sys, time
import torch, torch.nn as nn, torch.distributed as dist
import torchvision
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms as T
from PIL import Image

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def load_rgb(path):
    img = Image.open(path)
    img.draft("RGB", (256, 256))      # fast JPEG decode at reduced scale (same as the web app)
    return img.convert("RGB")

class ListDataset(Dataset):
    def __init__(self, items, img_dir, tf):
        self.items, self.img_dir, self.tf = items, img_dir, tf
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        rel, y = self.items[i]
        return self.tf(load_rgb(os.path.join(self.img_dir, rel + ".jpg"))), y

def read_list(path):
    items = []
    for line in open(path):
        if line.strip():
            rel, y = line.rstrip("\n").split("\t")
            items.append((rel, int(y)))
    return items

def log(rank, *a):
    if rank == 0:
        print(*a, flush=True)

def main():
    job = json.load(open(sys.argv[1]))
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local)
        dev = torch.device("cuda", local)
        torch.backends.cudnn.benchmark = True
    else:
        dev = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    torch.manual_seed(job["seed"] + rank)
    log(rank, f"[worker] world_size={world} device={dev} "
              f"gpu={torch.cuda.get_device_name(local) if cuda else 'cpu'} mode={job['mode']}")

    n_cls = len(job["classes"])
    tf_train = T.Compose([T.RandomResizedCrop(job["img"], scale=(0.35, 1.0), antialias=True),
                          T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])
    tf_eval = T.Compose([T.Resize(job["resize"], antialias=True), T.CenterCrop(job["img"]),
                         T.ToTensor(), T.Normalize(MEAN, STD)])
    train_ds = ListDataset(read_list(job["fit_list"]), job["img_dir"], tf_train)
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True,
                                 seed=job["seed"], drop_last=True)
    nw = job["workers"]
    loader = DataLoader(train_ds, batch_size=job["batch"], sampler=sampler, num_workers=nw,
                        pin_memory=cuda, drop_last=True, persistent_workers=nw > 0,
                        prefetch_factor=4 if nw > 0 else None)

    model = torchvision.models.resnet50(
        weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if job["init"] == "imagenet" else None)
    model.fc = nn.Linear(model.fc.in_features, n_cls)
    if job["init"] not in ("imagenet", "scratch"):
        ck = torch.load(job["init"], map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state_dict"])
        log(rank, f"[worker] loaded checkpoint {job['init']}")
    model = model.to(dev, memory_format=torch.channels_last)
    net = nn.parallel.DistributedDataParallel(model, device_ids=[local] if cuda else None) if world > 1 else model

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.SGD([{"params": decay, "weight_decay": 1e-4},
                           {"params": no_decay, "weight_decay": 0.0}],
                          lr=job["lr"], momentum=0.9, nesterov=True)
    steps_per_epoch = len(loader)
    total = max(1, steps_per_epoch * job["epochs"])
    warm = min(job["warmup_steps"], total // 2)
    def lr_at(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    epoch_secs = []
    log(rank, f"[worker] train images={len(train_ds)} steps/epoch={steps_per_epoch} "
              f"global batch={job['batch'] * world} epochs={job['epochs']}")
    for ep in range(job["epochs"]):
        net.train()
        sampler.set_epoch(ep)
        if cuda:
            torch.cuda.synchronize()
        if world > 1:
            dist.barrier()
        t0 = time.time()
        run_loss, seen = 0.0, 0
        for it, (x, y) in enumerate(loader):
            x = x.to(dev, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
                loss = crit(net(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * y.size(0)
            seen += y.size(0)
            if (it + 1) % 100 == 0:
                log(rank, f"  epoch {ep + 1} step {it + 1}/{steps_per_epoch} loss {run_loss / seen:.4f}")
        if cuda:
            torch.cuda.synchronize()
        if world > 1:
            dist.barrier()
        dt = time.time() - t0
        epoch_secs.append(dt)
        log(rank, f"[worker] epoch {ep + 1}/{job['epochs']} time {dt:.1f}s "
                  f"train loss {run_loss / max(1, seen):.4f} lr {sched.get_last_lr()[0]:.5f}")

    result = {"epoch_seconds": epoch_secs, "world_size": world, "n_train": len(train_ds)}
    if job["evaluate"]:
        test = read_list(job["test_list"])
        shard = test[rank::world]                  # every test image exactly once across ranks
        test_loader = DataLoader(ListDataset(shard, job["img_dir"], tf_eval), batch_size=128,
                                 shuffle=False, num_workers=nw, pin_memory=cuda)
        net.eval()
        correct = torch.zeros(2, dtype=torch.float64, device=dev)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
            for x, y in test_loader:
                x = x.to(dev, non_blocking=True, memory_format=torch.channels_last)
                y = y.to(dev, non_blocking=True)
                pred = model(x).argmax(1)
                correct[0] += (pred == y).sum()
                correct[1] += y.numel()
        if world > 1:
            dist.all_reduce(correct)
        result["correct"], result["total"] = int(correct[0].item()), int(correct[1].item())
        result["accuracy"] = result["correct"] / result["total"]
        log(rank, f"[worker] TEST top-1 accuracy = {result['accuracy']:.4f} "
                  f"({result['correct']}/{result['total']})")
    if rank == 0:
        if job["save"]:
            sd = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
            torch.save({"state_dict": sd, "classes": job["classes"], "arch": "resnet50",
                        "image_size": job["img"], "resize": job["resize"]}, job["save"])
        json.dump(result, open(job["result"], "w"))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
'''


def sh(cmd):
    """Run a command and copy its output into the Kaggle log line by line."""
    print("$", " ".join(map(str, cmd)), flush=True)
    p = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise SystemExit(f"command failed with exit code {p.returncode}")


def find_inputs():
    """Locate Food-101, the data dataset and the checkpoint dataset under /kaggle/input."""
    food = data = ckpt = None
    for root, dirs, files in os.walk(INPUT):
        root = Path(root)
        if len(root.relative_to(INPUT).parts) > 6:
            dirs[:] = []
            continue
        if "images" in dirs and (root / "meta" / "classes.txt").is_file():
            food = food or root
        dirs[:] = [d for d in dirs if d != "images"]          # never walk the 101k images
        if "pdc_split_config.json" in files:
            data = data or root
        if "model.pt" in files:
            ckpt = ckpt or root
    return food, data, ckpt


def gpu_report():
    import torch
    n = torch.cuda.device_count()
    print(f"GPU count: {n}", flush=True)
    for i in range(n):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
    try:
        sh(["nvidia-smi", "-L"])
    except Exception:
        pass
    return n


def run_workers(nproc, job, tag):
    job_path = WORK / f"_job_{tag}.json"
    job_path.write_text(json.dumps(job))
    t0 = time.time()
    sh([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
        WORK / "_ddp_worker.py", job_path])
    wall = time.time() - t0
    res = json.loads(Path(job["result"]).read_text())
    res["wall_seconds"] = wall
    return res


def main():
    t_start = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    n_gpu = gpu_report()
    nproc = max(1, n_gpu) if n_gpu else int(os.environ.get("PDC_CPU_PROCS", 1))
    food, data_dir, ckpt_dir = find_inputs()
    print(f"Food-101: {food}\nData dataset: {data_dir}\nCheckpoint dataset: {ckpt_dir}", flush=True)
    if food is None or data_dir is None:
        raise SystemExit("Food-101 or the data dataset is not attached (see kernel-metadata.json)")

    # Rebuild this student's split with the exact split.py + config that are in the data dataset.
    spec = importlib.util.spec_from_file_location("split", data_dir / "split.py")
    split_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(split_mod)
    cfg = json.loads((data_dir / "pdc_split_config.json").read_text())
    train_ids, test_ids, _ = split_mod.split(cfg["seed"], food, cfg["train_frac"], cfg["test_frac"])
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    print(f"split: train={len(train_ids)} test={len(test_ids)} classes={len(classes)}", flush=True)

    retrain = ckpt_dir is not None and bool(RUN_INFO.get("batch")) and not RUN_INFO.get("force_first")
    if ckpt_dir is not None and not RUN_INFO.get("batch") and not RUN_INFO.get("force_first"):
        raise SystemExit("A model.pt already exists but no batch was given: nothing to retrain on")

    lists = WORK / "_lists"
    lists.mkdir(exist_ok=True)
    (lists / "test.txt").write_text("".join(f"{r}\t{cidx[r.split('/')[0]]}\n" for r in test_ids))
    test_set = set(test_ids)

    if retrain:
        batch = RUN_INFO["batch"]
        csv_path = data_dir / f"{batch}.csv"
        if csv_path.is_file():
            text = csv_path.read_text()
            print(f"batch rows read from dataset file {csv_path}", flush=True)
        else:   # dataset version not visible yet: use the copy Jenkins embedded in this script
            text = base64.b64decode(RUN_INFO["batch_csv_b64"]).decode()
            print(f"WARNING: {csv_path} not found, using the batch copy embedded by Jenkins", flush=True)
        rows, skipped = [], 0
        for r in csv.DictReader(io.StringIO(text)):
            img = (r.get("image_id") or "").strip()
            lab = (r.get("label") or "").strip()
            if lab in cidx and img and img not in test_set and (food / "images" / f"{img}.jpg").is_file():
                rows.append((img, cidx[lab]))           # class always taken from the label column
            else:
                skipped += 1
        rng = random.Random(int(RUN_INFO.get("build", 0)))
        extra = rng.sample(train_ids, min(RETRAIN_EXTRA, len(train_ids)))
        fit = rows + [(r, cidx[r.split("/")[0]]) for r in extra]
        print(f"retrain on {batch}: {len(rows)} batch rows (+{skipped} skipped) + {len(extra)} train.txt images",
              flush=True)
    else:
        fit = [(r, cidx[r.split("/")[0]]) for r in train_ids]
    (lists / "fit.txt").write_text("".join(f"{r}\t{y}\n" for r, y in fit))
    (WORK / "_ddp_worker.py").write_text(WORKER)

    base = {"classes": classes, "img_dir": str(food / "images"), "fit_list": str(lists / "fit.txt"),
            "test_list": str(lists / "test.txt"), "img": 224, "resize": 256, "batch": BATCH_PER_GPU,
            "seed": 1234 + int(RUN_INFO.get("build", 0))}
    cpus = os.cpu_count() or 2
    old_metrics = {}
    if not retrain:
        # Download the ImageNet weights once, before the worker processes start.
        if os.environ.get("PDC_INIT") != "scratch":
            import torchvision
            torchvision.models.ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=False)
        init = os.environ.get("PDC_INIT", "imagenet")
        bench = None
        if BENCH_1GPU and (n_gpu >= 2 or os.environ.get("PDC_BENCH_FORCE") == "1"):
            print("\n=== Timing one epoch on 1 GPU (for the speedup table, result not kept) ===", flush=True)
            bench = run_workers(1, dict(base, mode="bench-1gpu", init=init, epochs=1, lr=LR_FIRST / 2,
                                        warmup_steps=500, workers=cpus, evaluate=False, save="",
                                        result=str(WORK / "_bench.json")), "bench")
        print(f"\n=== First run: {nproc} GPU(s), {EPOCHS_FIRST} epochs on all of train.txt ===", flush=True)
        res = run_workers(nproc, dict(base, mode="first", init=init, epochs=EPOCHS_FIRST, lr=LR_FIRST,
                                      warmup_steps=500, workers=max(1, cpus // nproc), evaluate=True,
                                      save=str(WORK / "model.pt"), result=str(WORK / "_result.json")), "main")
        ep = res["epoch_seconds"]
        epoch_n = sum(ep[1:]) / len(ep[1:]) if len(ep) > 1 else ep[0]   # skip warm-up epoch 1
        metrics = {
            "accuracy": round(res["accuracy"], 4),
            "model_version": RUN_INFO.get("model_version", "build-0"),
            "trained_on_batch": "none",
            "gpus": res["world_size"],
            "train_minutes": round(res["wall_seconds"] / 60, 1),
            "student_id": STUDENT_ID,
            "epochs": EPOCHS_FIRST,
            "epoch_seconds_ngpu": round(epoch_n, 1),
            "epoch_seconds_first_ngpu": round(ep[0], 1),
            "epoch_seconds_1gpu": round(bench["epoch_seconds"][0], 1) if bench else None,
        }
        if bench:
            metrics["speedup_epoch"] = round(metrics["epoch_seconds_1gpu"] / metrics["epoch_seconds_first_ngpu"], 2)
    else:
        old_metrics = json.loads((ckpt_dir / "metrics.json").read_text())
        res = run_workers(nproc, dict(base, mode="retrain", init=str(ckpt_dir / "model.pt"),
                                      epochs=EPOCHS_RETRAIN, lr=LR_RETRAIN, warmup_steps=100,
                                      workers=max(1, cpus // nproc), evaluate=True,
                                      save=str(WORK / "model.pt"), result=str(WORK / "_result.json")), "main")
        metrics = dict(old_metrics)          # keeps gpus, train_minutes and the timing fields of run 1
        metrics.update({
            "accuracy": round(res["accuracy"], 4),
            "model_version": RUN_INFO["model_version"],
            "trained_on_batch": RUN_INFO["batch"],
            "student_id": STUDENT_ID,
            "previous_accuracy": old_metrics.get("accuracy"),
            "retrain_minutes": round(res["wall_seconds"] / 60, 1),
            "retrain_images": res["n_train"],
        })
    metrics["kaggle_run_minutes"] = round((time.time() - t_start) / 60, 1)
    (WORK / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nmetrics.json:\n" + json.dumps(metrics, indent=2), flush=True)

    # Keep only model.pt and metrics.json as the kernel output.
    for p in [WORK / "_ddp_worker.py", *WORK.glob("_job_*.json"), WORK / "_bench.json", WORK / "_result.json"]:
        p.unlink(missing_ok=True)
    for p in lists.iterdir():
        p.unlink()
    lists.rmdir()


main()
