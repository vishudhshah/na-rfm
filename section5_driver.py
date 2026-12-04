"""DSC 180 section 5 replication driver: all offline parts + five 256-image rows + eval + timing.
Runs on the DSMLP GPU pod; every step is resumable (skips outputs that already exist)."""
import json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path.home() / "private" / "dsc180-starter" / "na-rfm"
TFG = REPO / "baselines/tfg"
STARTER = REPO.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "baselines/tfg"))  # 'from utils.env_utils import *' inside TFG needs this root
os.environ["PYTHONPATH"] = f"{REPO}:{TFG}"   # the notebook sets this for the scripts it runs

BY_CLASS = STARTER / "cifar10" / "train_by_class"
FILTERS = REPO / "repro/assets/cifar10_filters"
CONCEPTS = REPO / "repro/assets/cifar10_concepts"
T2 = REPO / "results/table2"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CKPT = REPO / "data/checkpoints/openai_cifar10.pt"
PY = sys.executable
N = 256  # images per class per row, seeds 0..255


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def run(cmd):
    log("$", cmd)
    t0 = time.time()
    p = subprocess.run(cmd, shell=True, cwd=REPO, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = "\n".join(l for l in p.stdout.splitlines() if "it/s]" not in l and "s/it]" not in l)[-600:]
    print(tail, flush=True)
    if p.returncode:
        raise RuntimeError(f"exit {p.returncode}: {cmd}")
    log(f"[{time.time() - t0:.0f}s] ok")


def setup_env():
    # fresh pod = fresh conda env; repos and fixes live on the shared FS and persist
    missing = subprocess.run(f"{PY} -c \"import datasets, sklearn, scipy, transformers, gdown\"",
                             shell=True).returncode != 0
    if missing:
        run(f"{PY} -m pip install -q datasets scikit-learn scipy transformers gdown")
    for path, old, new in [
        (REPO / "repro/evaluate_saved_samples.py", 'load_dataset("cifar10")', 'load_dataset("uoft-cs/cifar10")'),
        (TFG / "evaluations/utils/torch_sqrtm.py",
         "from scipy.linalg._matfuncs_sqrtm_triu import within_block_loop",
         "import scipy.linalg._matfuncs_sqrtm\nfrom scipy.linalg._matfuncs_sqrtm_triu import within_block_loop"),
    ]:
        text = path.read_text()
        if new not in text:
            path.write_text(text.replace(old, new))
    log("env ready")


# ---------- a. offline parts ----------
def build_filters():
    if all((FILTERS / f"class_{k}.pt").exists() for k in range(10)):
        log("filters: all present")
        return
    run(f"{PY} pca/build_filters.py --image-root {BY_CLASS} --output-dir {FILTERS} "
        f"--image-size 32 --components 1000 --backend cpu --classes 0 2 3 4 5 6 7 8 9 --num-images 5000")


def build_concepts():
    if all((CONCEPTS / f"class_{k}.pt").exists() for k in range(10)):
        log("concepts: all present")
        return
    from datasets import load_dataset
    from torch.utils.data import DataLoader, TensorDataset
    from na_rfm.activation_collection import collect_activations
    from na_rfm.model_loaders import load_openai_unet
    from na_rfm.rfm_training import RFMTrainConfig, get_direction, train_binary_rfm

    SIGMA = 0.21
    cifar = load_dataset("uoft-cs/cifar10", split="train")
    labels = np.array(cifar["label"])
    pixels = np.stack([np.asarray(img) for img in cifar["img"]])
    first = np.concatenate([np.flatnonzero(labels == k)[:1000] for k in range(10)])
    images = torch.from_numpy(pixels[first]).permute(0, 3, 1, 2).float() / 127.5 - 1
    loader = DataLoader(TensorDataset(images, torch.from_numpy(labels[first])), batch_size=250)
    unet = load_openai_unet(str(CKPT), image_size=32, device="cuda")
    torch.manual_seed(0)
    H, H_labels = collect_activations(unet, loader, block_name="input_blocks_9",
                                      alpha_prod_t=1 / (1 + SIGMA ** 2), timestep=60, device="cuda")
    del unet
    torch.cuda.empty_cache()
    log("features h:", tuple(H.shape))
    config = RFMTrainConfig(bandwidth=100.0, reg=1e-3, n_iters=5, top_k=3, device="cuda")
    for k in range(10):
        f = CONCEPTS / f"class_{k}.pt"
        if f.exists():
            continue
        t0 = time.time()
        result = train_binary_rfm(H, H_labels, target_value=k, config=config)
        v = get_direction(result, topk=3).cpu()
        torch.save({"direction": v, "eigenvectors": result.eigenvectors.cpu(),
                    "eigenvalues": result.eigenvalues.cpu(), "sign": int(result.sign),
                    "auc": float(result.best_auc), "block_name": "input_blocks_9",
                    "timestep": 60, "sigma": SIGMA}, f)
        log(f"class {k} ({CLASSES[k]}): AUC {result.best_auc:.3f} ({time.time() - t0:.0f} s)")


# ---------- b. five rows ----------
NA_RFM_ROWS = {
    "unguided": "--gaussian-strength 0 --rfm-strength 0",
    "rfm_only_every_step": "--gaussian-strength 0 --rfm-strength 1 --rfm-sigma-hi 200",
    "na_rfm": "",
}
NA_ONLY_ROWS = {"na_only_lam3": 3.0, "na_only_lam8": 8.0}


def na_rfm_row(name, flags):
    for k in range(10):
        if (T2 / name / CLASSES[k] / "samples.pt").exists():
            continue
        run(f"{PY} repro/run_cifar10_na_rfm.py --classes {k} --num-samples {N} --batch-size 64 "
            f"--seed-start 0 --output-dir {T2 / name} {flags}")


def na_only_row(name, strength):
    out = T2 / name
    for k in range(10):
        if (out / CLASSES[k] / "samples.pt").exists():
            continue
        run(f"{PY} repro/run_cifar10_na_only.py --class-idx {k} --mode diff --strength {strength} "
            f"--num-seeds {N} --batch-size 64 --inference-steps 100 --start-step 0 --end-step 50 "
            f"--eval-mode hf_convnext --output-dir {out}")
        # run_cifar10_na_only.py also writes a same-prefix .png grid; only the .pt is a torch dict
        flat = sorted(p for p in out.glob(f"{CLASSES[k]}_mode=diff_str={strength}_*") if p.suffix == ".pt")
        assert flat, f"na_only produced no file for {CLASSES[k]}"
        # flat file written by the repo's own run_cifar10_na_only.py on this pod: trusted, dict-shaped
        d = torch.load(flat[0], map_location="cpu", weights_only=False)
        (out / CLASSES[k]).mkdir(parents=True, exist_ok=True)
        torch.save(d["samples"][:N], out / CLASSES[k] / "samples.pt")
        log(f"{name}/{CLASSES[k]}: {tuple(d['samples'][:N].shape)} -> samples.pt")


def evaluate(name):
    out = T2 / name
    if (out / "quality.json").exists():
        return
    run(f"{PY} repro/evaluate_saved_samples.py --dataset cifar10 --samples-root {out} "
        f"--targets all --output {out / 'quality.json'} --batch-size 64")


# ---------- c. timing, batch 64 ----------
def time_it(draw, batch, repeats):
    times = []
    for _ in range(repeats + 1):  # first batch warms up the GPU
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            draw()
        torch.cuda.synchronize()
        times.append(time.time() - t0)
    return min(times[1:]) / batch


def timing():
    f = T2 / "timing.json"
    if f.exists():
        return json.loads(f.read_text())
    from na_rfm.ddim_sampling import build_ddim_schedule
    from na_rfm.model_loaders import load_openai_unet
    from repro import run_cifar10_na_only as na_only
    from repro.run_cifar10_na_rfm import parse_args, sample_class

    unet = load_openai_unet(str(CKPT), image_size=32, device="cuda")
    batch, repeats = 64, 2
    res = {}
    for name, flags in NA_RFM_ROWS.items():
        args = parse_args(f"--classes 1 --num-samples {batch} --batch-size {batch} {flags}".split())
        schedule = build_ddim_schedule(1000, args.inference_steps, 0.0001, 0.02, "cuda")
        res[name] = time_it(lambda: sample_class(unet=unet, schedule=schedule, class_idx=1, args=args), batch, repeats)
    for name, strength in NA_ONLY_ROWS.items():
        schedule = na_only.build_ddim_schedule(1000, 100, 0.0001, 0.02, "cuda")
        guidance = na_only.WienerGuidance(str(FILTERS / "class_1.pt"), str(FILTERS / "full_dataset.pt"),
                                          mode="diff", strength=strength, start_step=0, end_step=50,
                                          num_components=1000, device="cuda")
        res[name] = time_it(lambda: na_only.sample_with_wiener_guidance(
            unet, schedule, guidance, batch, na_only.StackedRandomGenerator("cuda", list(range(batch)))), batch, repeats)
    f.write_text(json.dumps(res, indent=2))
    log("timing (s/image, batch 64):", json.dumps(res))
    return res


# ---------- d. first-16 grids for every row/class ----------
def as_image(v):
    return np.clip(v.reshape(3, 32, 32).transpose(1, 2, 0) / 2 + 0.5, 0, 1)


def grids(name):
    out = T2 / name
    for k in range(10):
        d = out / CLASSES[k]
        g = d / "grid16.png"
        if not (d / "samples.pt").exists() or g.exists():
            continue
        s = torch.load(d / "samples.pt", map_location="cpu", weights_only=False)
        s = s["samples"] if isinstance(s, dict) else s
        tile = np.ones((4 * 34, 4 * 34, 3))
        for i, x in enumerate(s[:16]):
            r, c = divmod(i, 4)
            tile[r * 34 + 1:r * 34 + 33, c * 34 + 1:c * 34 + 33] = as_image(x.numpy())
        Image.fromarray((tile * 255).astype(np.uint8)).save(g)


def summary():
    rows = {}
    for name in list(NA_RFM_ROWS) + list(NA_ONLY_ROWS):
        out = T2 / name
        q = out / "quality.json"
        if not q.exists():
            continue
        d = json.loads(q.read_text())
        # quality.json is FID/IS-only: NA_RFM rows carry accuracy in the sampler's row summary.json,
        # na_only rows inside the flat .pt (key 'accuracy')
        s = out / "summary.json"
        acc = json.loads(s.read_text()).get("average_accuracy") if s.exists() else None
        per_acc = {}
        if acc is None and name in NA_ONLY_ROWS:
            for k in range(10):
                flat = sorted(p for p in out.glob(f"{CLASSES[k]}_mode=diff_str={NA_ONLY_ROWS[name]}_*")
                              if p.suffix == ".pt")
                if flat:
                    fd = torch.load(flat[0], map_location="cpu", weights_only=False)
                    per_acc[CLASSES[k]] = float(fd["accuracy"])
            acc = round(sum(per_acc.values()) / len(per_acc), 2) if per_acc else None
        rows[name] = {"accuracy": acc, "fid": d.get("average_fid"),
                      "per_class": {c["name"]: {"accuracy": per_acc.get(c["name"]), "fid": c["fid"]}
                                    for c in d.get("classes", [])}}
    (T2 / "summary.json").write_text(json.dumps(rows, indent=2))
    log("summary:", json.dumps({k: (v["accuracy"], round(v["fid"], 1)) for k, v in rows.items()}))


if __name__ == "__main__":
    log("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
    setup_env()
    build_filters()
    build_concepts()
    for name, flags in NA_RFM_ROWS.items():
        log("ROW", name)
        na_rfm_row(name, flags)
        evaluate(name)
        grids(name)
    for name, strength in NA_ONLY_ROWS.items():
        log("ROW", name)
        na_only_row(name, strength)
        evaluate(name)
        grids(name)
    timing()
    summary()
    log("ALL DONE")
