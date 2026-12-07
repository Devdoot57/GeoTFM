"""
3D N-Body Benchmarking: GeoTDM (DDPM / DDIM / DPM-Solver++ 2M) vs. GeoTFM.

Examples
--------
# Full Charged Particles benchmark (both cond & uncond, all fast + FM solvers + DDPM-1000)
python experiments/benchmark_nbody.py --dataset charged --modes cond uncond --device 0

# Unconditional 10-Body Gravity with 3-seed evaluation
python experiments/benchmark_nbody.py --dataset gravity --modes uncond --score_runs 3 --device 0

# Unconditional Spring Dynamics (without 1000-step DDPM)
python experiments/benchmark_nbody.py --dataset springs --modes uncond --skip_ddpm1000 --device 0

# Rebuild summary.csv and summary.md from existing metrics.json files without re-running
python experiments/benchmark_nbody.py --dataset charged --summarize_only
"""

import argparse
import csv
import json
import os
import pickle
import random
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from easydict import EasyDict
from torch_geometric.loader import DataLoader
from torch_geometric.nn.pool import global_mean_pool

sys.path.append("./")

from datasets.nbody import NBody
from diffusion.GeoTDM import GeoTDM, LossType, ModelMeanType, ModelVarType
from diffusion.GeoTFM import GeoTFM
from diffusion.fast_samplers import GeoTDMFastSampler
from experiments.scores import classification_score, marginal_score, predictive_score
from models.EGTN import EGTN
from utils.misc import set_seed

try:
    from visualize_nbody import visualize_samples_pkl
except ImportError:
    visualize_samples_pkl = None


# Registries

DATASET_REGISTRY: Dict[str, Dict] = {
    "charged": {
        "test_name": "nbody_test",
        "test_suffix": "test_charged5_initvel1",
        "batch_size": 128,
        "geotdm_cond_dir": "outputs/nbody_GeoTDM_cond",
        "geotdm_uncond_dir": "outputs/nbody_GeoTDM_uncond",
        "geotfm_cond_dir": "outputs/nbody_GeoTFM_cond",
        "geotfm_uncond_dir": "outputs/nbody_GeoTFM_uncond",
        "yaml_prefix": "nbody",
    },
    "springs": {
        "test_name": "spring_test",
        "test_suffix": "test_springs5_initvel1",
        "batch_size": 128,
        "geotdm_cond_dir": "outputs/spring_GeoTDM_cond",
        "geotdm_uncond_dir": "outputs/spring_GeoTDM_uncond",
        "geotfm_cond_dir": "outputs/spring_GeoTFM_cond",
        "geotfm_uncond_dir": "outputs/spring_GeoTFM_uncond",
        "yaml_prefix": "spring",
    },
    "gravity": {
        "test_name": "gravity_test",
        "test_suffix": "test_gravity10_initvel1",
        "batch_size": 64,
        "geotdm_cond_dir": "outputs/gravity_GeoTDM_cond",
        "geotdm_uncond_dir": "outputs/gravity_GeoTDM_uncond",
        "geotfm_cond_dir": "outputs/gravity_GeoTFM_cond",
        "geotfm_uncond_dir": "outputs/gravity_GeoTFM_uncond",
        "yaml_prefix": "gravity",
    },
}

SOLVER_FAMILY: Dict[str, str] = {
    "ddpm": "GeoTDM",
    "ddim": "GeoTDM",
    "dpmpp2m": "GeoTDM",
    "euler": "GeoTFM",
    "midpoint": "GeoTFM",
    "rk4": "GeoTFM",
}

SOLVER_NFES_PER_STEP: Dict[str, int] = {
    "ddpm": 1,
    "ddim": 1,
    "dpmpp2m": 1,
    "euler": 1,
    "midpoint": 2,
    "rk4": 4,
}


# Utilities

def cuda_sync(device: int) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)


def find_train_yaml(train_dir: str, preferred_name: str) -> str:
    cand = os.path.join(train_dir, preferred_name)
    if os.path.exists(cand):
        return cand
    yamls = sorted(f for f in os.listdir(train_dir) if f.endswith(".yaml"))
    if not yamls:
        raise FileNotFoundError(f"No training YAML found in {train_dir}")
    return os.path.join(train_dir, yamls[0])


def load_egtn(train_dir: str, preferred_yaml: str, ckpt_name: str, device: int) -> Tuple[EGTN, EasyDict, str]:
    yaml_path = find_train_yaml(train_dir, preferred_yaml)
    with open(yaml_path, "r") as f:
        train_cfg = EasyDict(yaml.safe_load(f))

    net = EGTN(**train_cfg.denoise_model).to(device)
    ckpt_path = os.path.join(train_dir, f"ckpt_{ckpt_name}.pt")
    ckpt = torch.load(ckpt_path, map_location=f"cuda:{device}")
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if any(k.startswith("module.") for k in sd):
        sd = {k[7:]: v for k, v in sd.items()}
    net.load_state_dict(sd)
    net.eval()
    return net, train_cfg, ckpt_path


def warmup_network(net: EGTN, first_batch, mode: str, cond_mask_intervals, tot_len: int, device: int) -> None:
    with torch.no_grad():
        data = first_batch.to(device)
        mk = {
            "h": data.h,
            "edge_index": data.edge_index,
            "edge_attr": data.edge_attr,
            "batch": data.batch,
            "x_given": data.x,
        }
        if mode == "cond":
            cm = torch.zeros(1, 1, data.x.size(-1)).to(data.x)
            for a, b in cond_mask_intervals:
                cm[..., a:b] = 1
            mk["cond_mask"] = cm
            x_in = data.x[..., ~cm.view(-1).bool()]
        else:
            x_in = data.x[..., :tot_len]
        t_dummy = torch.zeros(x_in.size(0), device=device, dtype=x_in.dtype)
        _ = net(diffusion_t=t_dummy, x=x_in, **mk)
    cuda_sync(device)


def build_sweep(solvers: List[str], nfes: List[int], skip_ddpm1000: bool) -> List[Dict]:
    sweep = []
    for solver in solvers:
        family = SOLVER_FAMILY[solver]
        if solver == "ddpm":
            if not skip_ddpm1000:
                sweep.append({
                    "run_name": "geotdm_ddpm_1000",
                    "family": family,
                    "solver": solver,
                    "num_steps": 1000,
                    "nfes": 1000,
                })
            continue

        mult = SOLVER_NFES_PER_STEP[solver]
        for nfe in nfes:
            if nfe % mult != 0 or nfe < mult:
                continue
            num_steps = nfe // mult
            prefix = "geotdm" if family == "GeoTDM" else "geotfm"
            sweep.append({
                "run_name": f"{prefix}_{solver}_{nfe}",
                "family": family,
                "solver": solver,
                "num_steps": num_steps,
                "nfes": nfe,
            })
    return sweep


def build_sample_fn(spec: Dict, net: EGTN, train_cfg: EasyDict, mode: str, device: int) -> Callable:
    solver = spec["solver"]
    num_steps = spec["num_steps"]

    if spec["family"] == "GeoTDM":
        geotdm = GeoTDM(
            denoise_network=net,
            model_mean_type=ModelMeanType.EPSILON,
            model_var_type=ModelVarType.FIXED_LARGE,
            loss_type=LossType.MSE,
            device=device,
            rescale_timesteps=False,
            beta_schedule_name=train_cfg.diffusion.beta_schedule_name,
            num_timesteps=train_cfg.diffusion.num_timesteps,
            mode=mode,
        )
        if solver == "ddpm":
            return lambda shape, mk: geotdm.p_sample_loop(shape=shape, progress=False, model_kwargs=mk)
        fast = GeoTDMFastSampler(net, geotdm.alphas_cumprod, mode=mode, rescale_timesteps=False)
        return lambda shape, mk: fast.sample(solver=solver, shape=shape, num_steps=num_steps, model_kwargs=mk)

    fm_kwargs = dict(train_cfg.flow_matching)
    fm_kwargs["solver"] = solver
    fm_kwargs["num_steps"] = num_steps
    geotfm = GeoTFM(velocity_network=net, device=device, **fm_kwargs)
    return lambda shape, mk: geotfm.p_sample_loop(shape=shape, progress=False, model_kwargs=mk)


# Evaluation

def eval_cond(
    spec: Dict,
    dataset_name: str,
    sample_fn: Callable,
    train_cfg: EasyDict,
    dataloader: DataLoader,
    out_dir: str,
    device: int,
    K: int,
    seed: int,
    save_viz: bool,
    num_viz: int,
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    set_seed(seed)
    cond_intervals = train_cfg.train.cond_mask

    minADE_all, minFDE_all, aveADE_all, aveFDE_all = [], [], [], []
    all_samples_k0 = []
    n_trajs = 0
    time_k1_sec, time_total_sec = 0.0, 0.0

    with torch.no_grad():
        for data in dataloader:
            data = data.to(device)
            mk = {
                "h": data.h,
                "edge_index": data.edge_index,
                "edge_attr": data.edge_attr,
                "batch": data.batch,
                "x_given": data.x,
            }
            x_start = data.x
            cond_mask = torch.zeros(1, 1, x_start.size(-1)).to(x_start)
            for a, b in cond_intervals:
                cond_mask[..., a:b] = 1
            mk["cond_mask"] = cond_mask
            mask_bool = cond_mask.view(-1).bool()
            x_target = x_start[..., ~mask_bool]
            shape_to_pred = x_target.shape

            ADE_K, FDE_K = [], []
            for k in range(K):
                cuda_sync(device)
                t0 = time.perf_counter()
                x_out = sample_fn(shape_to_pred, mk)
                cuda_sync(device)
                dt = time.perf_counter() - t0
                time_total_sec += dt

                if k == 0:
                    time_k1_sec += dt
                    x_full = x_start.clone()
                    x_full[..., ~mask_bool] = x_out
                    batch_copy = data.clone()
                    batch_copy["x_pred"] = x_full.detach()
                    all_samples_k0.append(batch_copy.cpu())

                dist_t = global_mean_pool((x_out - x_target).square().sum(dim=1).sqrt(), data.batch)
                ADE_K.append(dist_t.mean(dim=1))
                FDE_K.append(dist_t[..., -1])

            ADE_K = torch.stack(ADE_K, dim=-1)
            FDE_K = torch.stack(FDE_K, dim=-1)
            minADE_all.append(ADE_K.min(dim=-1).values)
            minFDE_all.append(FDE_K.min(dim=-1).values)
            aveADE_all.append(ADE_K.mean(dim=-1))
            aveFDE_all.append(FDE_K.mean(dim=-1))
            n_trajs += ADE_K.size(0)

    samples_pkl = os.path.join(out_dir, "samples.pkl")
    with open(samples_pkl, "wb") as f:
        pickle.dump(all_samples_k0, f)

    metrics = {
        "mode": "cond",
        "dataset": dataset_name,
        "run_name": spec["run_name"],
        "family": spec["family"],
        "solver": spec["solver"],
        "num_steps": spec["num_steps"],
        "nfes": spec["nfes"],
        "num_trajs": n_trajs,
        "K": K,
        "aveADE": float(torch.cat(aveADE_all).mean().item()),
        "aveFDE": float(torch.cat(aveFDE_all).mean().item()),
        "minADE": float(torch.cat(minADE_all).mean().item()),
        "minFDE": float(torch.cat(minFDE_all).mean().item()),
        "time_K1_sec": time_k1_sec,
        "time_K5_sec": time_total_sec,
        "ms_per_traj": (time_k1_sec / max(n_trajs, 1)) * 1000.0,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    if save_viz and visualize_samples_pkl is not None:
        viz_dir = os.path.join(out_dir, "visualization")
        os.makedirs(viz_dir, exist_ok=True)
        cond_str = ",".join(f"{a}:{b}" for a, b in cond_intervals)
        visualize_samples_pkl(
            samples_pkl=samples_pkl,
            out_dir=viz_dir,
            mode="cond",
            model_label=f"{spec['family']} ({spec['solver']}, {spec['nfes']} NFE)",
            sim=dataset_name,
            cond_intervals=cond_str,
            num_samples=num_viz,
            save_anim=True,
            num_anims=None,
        )
    return metrics


def eval_uncond(
    spec: Dict,
    dataset_name: str,
    sample_fn: Callable,
    train_cfg: EasyDict,
    dataloader: DataLoader,
    out_dir: str,
    device: int,
    seed: int,
    score_runs: int,
    save_viz: bool,
    num_viz: int,
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    set_seed(seed)
    tot_len = int(train_cfg.train.tot_len)

    all_samples = []
    n_trajs = 0
    time_sec = 0.0

    with torch.no_grad():
        for data in dataloader:
            data = data.to(device)
            mk = {
                "h": data.h,
                "edge_index": data.edge_index,
                "edge_attr": data.edge_attr,
                "batch": data.batch,
                "x_given": data.x,
            }
            x_start_ = data.x[..., :tot_len]
            cuda_sync(device)
            t0 = time.perf_counter()
            x_out = sample_fn(x_start_.shape, mk)
            cuda_sync(device)
            time_sec += time.perf_counter() - t0

            batch_copy = data.clone()
            batch_copy.x = x_start_
            batch_copy["x_pred"] = x_out.detach()
            all_samples.append(batch_copy.cpu())
            n_trajs += int(data.batch.max().item()) + 1

    samples_pkl = os.path.join(out_dir, "samples.pkl")
    with open(samples_pkl, "wb") as f:
        pickle.dump(all_samples, f)

    c_scores, p_scores = [], []
    for r in range(score_runs):
        run_seed = seed + 1000 * r
        random.seed(run_seed)
        np.random.seed(run_seed)
        torch.manual_seed(run_seed)
        c_scores.append(float(classification_score(all_samples)))
        p_scores.append(float(predictive_score(all_samples, mode="s2r")))
    m_score = float(marginal_score(all_samples, t=tot_len))

    metrics = {
        "mode": "uncond",
        "dataset": dataset_name,
        "run_name": spec["run_name"],
        "family": spec["family"],
        "solver": spec["solver"],
        "num_steps": spec["num_steps"],
        "nfes": spec["nfes"],
        "num_trajs": n_trajs,
        "score_runs": score_runs,
        "marginal": m_score,
        "classification": float(np.mean(c_scores)),
        "classification_std": float(np.std(c_scores)),
        "classification_runs": c_scores,
        "prediction": float(np.mean(p_scores)),
        "prediction_std": float(np.std(p_scores)),
        "prediction_runs": p_scores,
        "time_sec": time_sec,
        "ms_per_traj": (time_sec / max(n_trajs, 1)) * 1000.0,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    if save_viz and visualize_samples_pkl is not None:
        viz_dir = os.path.join(out_dir, "visualization")
        os.makedirs(viz_dir, exist_ok=True)
        visualize_samples_pkl(
            samples_pkl=samples_pkl,
            out_dir=viz_dir,
            mode="uncond",
            model_label=f"{spec['family']} ({spec['solver']}, {spec['nfes']} NFE)",
            sim=dataset_name,
            num_samples=num_viz,
            save_anim=True,
            num_anims=None,
        )
    return metrics


# Summarize results

def write_summary(base_dir: str, dataset_name: str) -> None:
    rows = []
    for mode in ("cond", "uncond"):
        mode_dir = os.path.join(base_dir, mode)
        if not os.path.isdir(mode_dir):
            continue
        for run_name in sorted(os.listdir(mode_dir)):
            mpath = os.path.join(mode_dir, run_name, "metrics.json")
            if os.path.isfile(mpath):
                with open(mpath, "r") as f:
                    rows.append(json.load(f))
    if not rows:
        print(f"No metrics.json files found under {base_dir}")
        return

    cond_rows = sorted([r for r in rows if r["mode"] == "cond"], key=lambda r: (r["family"], r["solver"], r["nfes"]))
    uncond_rows = sorted([r for r in rows if r["mode"] == "uncond"], key=lambda r: (r["family"], r["solver"], r["nfes"]))

    fields = [
        "mode", "run_name", "family", "solver", "num_steps", "nfes", "num_trajs",
        "aveADE", "aveFDE", "minADE", "minFDE",
        "marginal", "classification", "classification_std", "prediction", "prediction_std",
        "time_K1_sec", "time_K5_sec", "time_sec", "ms_per_traj",
    ]
    csv_path = os.path.join(base_dir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(cond_rows + uncond_rows)

    md_lines = [f"# {dataset_name.capitalize()} Benchmark Summary\n"]
    if cond_rows:
        md_lines += [
            "## Conditional Forecasting\n",
            "| Run | Family | Solver | NFEs | aveADE ↓ | aveFDE ↓ | minADE ↓ | minFDE ↓ | Time K=1 (s) | Time K=5 (s) |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in cond_rows:
            md_lines.append(
                f"| `{r['run_name']}` | {r['family']} | {r['solver']} | {r['nfes']} | "
                f"{r['aveADE']:.4f} | {r['aveFDE']:.4f} | {r['minADE']:.4f} | {r['minFDE']:.4f} | "
                f"{r['time_K1_sec']:.1f} | {r['time_K5_sec']:.1f} |"
            )
        md_lines.append("")

    if uncond_rows:
        md_lines += [
            "## Unconditional Generation\n",
            "| Run | Family | Solver | NFEs | Marginal ↓ | Classification ↑ | Prediction ↓ | Time (s) |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in uncond_rows:
            c_str = (
                f"{r['classification']:.4f} ± {r['classification_std']:.4f}"
                if r.get("score_runs", 1) > 1
                else f"{r['classification']:.4f}"
            )
            p_str = (
                f"{r['prediction']:.5f} ± {r['prediction_std']:.5f}"
                if r.get("score_runs", 1) > 1
                else f"{r['prediction']:.5f}"
            )
            md_lines.append(
                f"| `{r['run_name']}` | {r['family']} | {r['solver']} | {r['nfes']} | "
                f"{r['marginal']:.5f} | {c_str} | {p_str} | {r['time_sec']:.1f} |"
            )
        md_lines.append("")

    md_text = "\n".join(md_lines)
    md_path = os.path.join(base_dir, "summary.md")
    with open(md_path, "w") as f:
        f.write(md_text)
    print(f"Saved summaries to {csv_path} and {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified 3D N-Body Benchmark: GeoTDM vs. GeoTFM")
    parser.add_argument("--dataset", choices=list(DATASET_REGISTRY.keys()), required=True)
    parser.add_argument("--modes", nargs="+", choices=["cond", "uncond"], default=["uncond"])
    parser.add_argument(
        "--solvers",
        nargs="+",
        choices=list(SOLVER_FAMILY.keys()),
        default=["ddim", "dpmpp2m", "ddpm", "euler", "midpoint"],
    )
    parser.add_argument("--nfes", nargs="+", type=int, default=[10, 20, 40])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default=None, help="Defaults to benchmark_results/<dataset>")
    parser.add_argument("--data_root", type=str, default="datasets/datagen/N-body")
    parser.add_argument("--geotdm_cond_dir", type=str, default=None)
    parser.add_argument("--geotdm_uncond_dir", type=str, default=None)
    parser.add_argument("--geotfm_cond_dir", type=str, default=None)
    parser.add_argument("--geotfm_uncond_dir", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default="best")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--score_runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--save_viz", action="store_true")
    parser.add_argument("--num_viz", type=int, default=6)
    parser.add_argument("--skip_ddpm1000", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--summarize_only", action="store_true")
    args = parser.parse_args()

    reg = DATASET_REGISTRY[args.dataset]
    out_dir = args.out_dir or os.path.join("benchmark_results", args.dataset)
    batch_size = args.batch_size or reg["batch_size"]
    os.makedirs(out_dir, exist_ok=True)

    if args.summarize_only:
        write_summary(out_dir, args.dataset)
        return

    sweep = build_sweep(args.solvers, args.nfes, args.skip_ddpm1000)
    dir_map = {
        ("GeoTDM", "cond"): args.geotdm_cond_dir or reg["geotdm_cond_dir"],
        ("GeoTDM", "uncond"): args.geotdm_uncond_dir or reg["geotdm_uncond_dir"],
        ("GeoTFM", "cond"): args.geotfm_cond_dir or reg["geotfm_cond_dir"],
        ("GeoTFM", "uncond"): args.geotfm_uncond_dir or reg["geotfm_uncond_dir"],
    }

    for mode in args.modes:
        print(f"\n{'=' * 72}\nBenchmarking {args.dataset} — mode={mode} (batch_size={batch_size})\n{'=' * 72}")
        dataset = NBody(
            root=args.data_root,
            name=reg["test_name"],
            suffix=reg["test_suffix"],
            span=30,
            return_index=True,
            project=(mode == "uncond"),
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        first_batch = next(iter(dataloader))
        loaded_models: Dict[str, Tuple[EGTN, EasyDict]] = {}

        for spec in sweep:
            run_dir = os.path.join(out_dir, mode, spec["run_name"])
            if os.path.isfile(os.path.join(run_dir, "metrics.json")) and not args.force:
                print(f"[Skip] {mode}/{spec['run_name']} already exists")
                continue

            family = spec["family"]
            tdir = dir_map[(family, mode)]
            if not os.path.isdir(tdir):
                print(f"[Skip] {mode}/{spec['run_name']} — checkpoint dir not found: {tdir}")
                continue

            if family not in loaded_models:
                kind = "train" if family == "GeoTDM" else "fm"
                pref_yaml = f"{reg['yaml_prefix']}_{kind}_{mode}.yaml"
                net, tcfg, ckpt_path = load_egtn(tdir, pref_yaml, args.ckpt, args.device)
                print(f"Loaded {family} ({args.dataset}/{mode}) from {ckpt_path}")
                cond_int = tcfg.train.cond_mask if mode == "cond" else None
                tot_len = int(tcfg.train.tot_len) if mode == "uncond" else 20
                warmup_network(net, first_batch, mode, cond_int, tot_len, args.device)
                loaded_models[family] = (net, tcfg)

            net, tcfg = loaded_models[family]
            sample_fn = build_sample_fn(spec, net, tcfg, mode, args.device)
            print(f"\n>>> Running {mode}/{spec['run_name']} (solver={spec['solver']}, steps={spec['num_steps']}, NFEs={spec['nfes']})")

            if mode == "cond":
                m = eval_cond(spec, args.dataset, sample_fn, tcfg, dataloader, run_dir,
                              args.device, args.K, args.seed, args.save_viz, args.num_viz)
                print(f"    aveADE={m['aveADE']:.4f} | aveFDE={m['aveFDE']:.4f} | "
                      f"minADE={m['minADE']:.4f} | minFDE={m['minFDE']:.4f} | "
                      f"time(K=1)={m['time_K1_sec']:.1f}s | time(K={args.K})={m['time_K5_sec']:.1f}s")
            else:
                m = eval_uncond(spec, args.dataset, sample_fn, tcfg, dataloader, run_dir,
                                args.device, args.seed, args.score_runs, args.save_viz, args.num_viz)
                print(f"    Marg={m['marginal']:.5f} | Class={m['classification']:.4f}±{m['classification_std']:.4f} | "
                      f"Pred={m['prediction']:.5f}±{m['prediction_std']:.5f} | time={m['time_sec']:.1f}s")

            write_summary(out_dir, args.dataset)

    write_summary(out_dir, args.dataset)


if __name__ == "__main__":
    main()
