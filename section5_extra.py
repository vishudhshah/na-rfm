"""Section 5 'encouraged' extras: NA-RFM at 2048 images/class + NA-only lambda sweep + Figure-4-style plot.
Runs on the same pod AFTER section5_driver.py finishes; every step resumable."""
import json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path.home() / "private" / "dsc180-starter" / "na-rfm"
STARTER = REPO.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "baselines/tfg"))  # TFG root on sys.path for any direct imports
os.environ["PYTHONPATH"] = f"{REPO}:{REPO / 'baselines/tfg'}"

T2 = REPO / "results/table2"
FILTERS = REPO / "repro/assets/cifar10_filters"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CKPT = REPO / "data/checkpoints/openai_cifar10.pt"
PY = sys.executable
NEW_LAMBDAS = {"na_only_lam1": 1.0, "na_only_lam2": 2.0, "na_only_lam4": 4.0}
SWEEP_ORDER = ["na_only_lam1", "na_only_lam2", "na_only_lam3", "na_only_lam4", "na_only_lam8"]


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
    if subprocess.run(f"{PY} -c \"import datasets, sklearn, scipy, transformers, gdown\"",
                      shell=True).returncode != 0:
        run(f"{PY} -m pip install -q datasets scikit-learn scipy transformers gdown")
    log("env ready")


def na_rfm_row(name, flags, n):
    for k in range(10):
        if (T2 / name / CLASSES[k] / "samples.pt").exists():
            continue
        run(f"{PY} repro/run_cifar10_na_rfm.py --classes {k} --num-samples {n} --batch-size 64 "
            f"--seed-start 0 --output-dir {T2 / name} {flags}")


def na_only_row(name, strength, n):
    out = T2 / name
    for k in range(10):
        if (out / CLASSES[k] / "samples.pt").exists():
            continue
        run(f"{PY} repro/run_cifar10_na_only.py --class-idx {k} --mode diff --strength {strength} "
            f"--num-seeds {n} --batch-size 64 --inference-steps 100 --start-step 0 --end-step 50 "
            f"--eval-mode hf_convnext --output-dir {out}")
        # flat file written by the repo's own run_cifar10_na_only.py on this pod: trusted, dict-shaped
        # run_cifar10_na_only.py also writes a same-prefix .png grid; only the .pt is a torch dict
        flat = sorted(p for p in out.glob(f"{CLASSES[k]}_mode=diff_str={strength}_*") if p.suffix == ".pt")
        assert flat, f"na_only produced no file for {CLASSES[k]}"
        d = torch.load(flat[0], map_location="cpu", weights_only=False)
        (out / CLASSES[k]).mkdir(parents=True, exist_ok=True)
        torch.save(d["samples"][:n], out / CLASSES[k] / "samples.pt")
        log(f"{name}/{CLASSES[k]}: {tuple(d['samples'][:n].shape)} -> samples.pt")


def evaluate(name):
    out = T2 / name
    if (out / "quality.json").exists():
        return
    run(f"{PY} repro/evaluate_saved_samples.py --dataset cifar10 --samples-root {out} "
        f"--targets all --output {out / 'quality.json'} --batch-size 64")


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


def sweep_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = []
    for name in SWEEP_ORDER:
        q = T2 / name / "quality.json"
        if not q.exists():
            log(f"sweep: {name} has no quality.json yet, skipped")
            continue
        d = json.loads(q.read_text())
        pts.append((int(name.replace("na_only_lam", "")), float(d["average_fid"]), float(d["average_accuracy"])))
    if len(pts) < 3:
        log(f"sweep: only {len(pts)} points, skipping plot")
        return
    pts.sort()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot([p[1] for p in pts], [p[2] for p in pts], "o-", color="#d62728")
    for lam, fid, acc in pts:
        ax.annotate(f"$\\lambda$={lam}", (fid, acc), textcoords="offset points", xytext=(6, -10))
    ax.set_xlabel("FID, average of 10 classes (256 images/class)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Noise-alignment only: accuracy vs FID (Fig. 4 style)")
    ax.grid(alpha=.3)
    fig.savefig(T2 / "lambda_sweep.png", dpi=150, bbox_inches="tight")
    (T2 / "lambda_sweep.json").write_text(json.dumps([{"lam": l, "fid": f, "acc": a} for l, f, a in pts], indent=2))
    log("lambda sweep:", [(l, round(f, 1), round(a, 2)) for l, f, a in pts])


if __name__ == "__main__":
    log("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
    setup_env()
    log("ROW na_rfm_2048")
    na_rfm_row("na_rfm_2048", "", 2048)
    evaluate("na_rfm_2048")
    grids("na_rfm_2048")
    for name, lam in sorted(NEW_LAMBDAS.items(), key=lambda kv: kv[1]):
        log("ROW", name)
        na_only_row(name, lam, 256)
        evaluate(name)
        grids(name)
    sweep_plot()
    log("EXTRA_DONE")
