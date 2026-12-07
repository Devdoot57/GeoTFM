"""
Standalone 3D visualizer for GeoTDM / GeoTFM N-body trajectories..
"""

import argparse
import os
import pickle
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
import numpy as np


# Data loading

def parse_cond_intervals(spec: str, T: int) -> np.ndarray:
    """Parse '0:10' or '0:5,25:30' into a boolean mask of shape [T] (True = conditioning)."""
    mask = np.zeros(T, dtype=bool)
    if not spec:
        return mask
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        start_s, end_s = part.split(":")
        mask[int(start_s):int(end_s)] = True
    return mask


def _to_numpy(t) -> Optional[np.ndarray]:
    if t is None:
        return None
    if hasattr(t, "detach"):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def unpack_samples_pkl(samples_pkl: str, max_samples: Optional[int] = None) -> List[Dict[str, np.ndarray]]:
    """Unpack a list of PyG Batch objects into per-trajectory dicts."""
    with open(samples_pkl, "rb") as f:
        batches = pickle.load(f)

    trajs: List[Dict[str, np.ndarray]] = []
    running_id = 0

    for batch_data in batches:
        x_gt_all = _to_numpy(batch_data.x)
        x_pred_all = _to_numpy(batch_data["x_pred"])
        h_all = _to_numpy(batch_data.h)
        edge_index_all = _to_numpy(batch_data.edge_index)
        edge_attr_all = _to_numpy(getattr(batch_data, "edge_attr", None))
        batch_vec = _to_numpy(getattr(batch_data, "batch", None))
        sys_ids = _to_numpy(getattr(batch_data, "system_id", None))

        if batch_vec is None:
            batch_vec = np.zeros(x_gt_all.shape[0], dtype=np.int64)

        num_graphs = int(batch_vec.max()) + 1
        for g in range(num_graphs):
            node_mask = batch_vec == g
            node_idx = np.nonzero(node_mask)[0]
            node_offset = int(node_idx[0])

            if edge_index_all is not None and edge_index_all.size > 0:
                edge_mask = (batch_vec[edge_index_all[0]] == g)
                ei = edge_index_all[:, edge_mask] - node_offset
                ea = edge_attr_all[edge_mask] if edge_attr_all is not None else None
            else:
                ei = np.zeros((2, 0), dtype=np.int64)
                ea = None

            sid = int(sys_ids[g]) if (sys_ids is not None and len(sys_ids) > g) else running_id
            trajs.append({
                "x_gt": x_gt_all[node_mask],       # [N, 3, T]
                "x_pred": x_pred_all[node_mask],   # [N, 3, T]
                "h": h_all[node_mask],             # [N, F]
                "edge_index": ei,                  # [2, E]
                "edge_attr": ea,                   # [E, F_e] or None
                "system_id": sid,
            })
            running_id += 1
            if max_samples is not None and len(trajs) >= max_samples:
                return trajs

    return trajs


def infer_sim_type(traj: Dict[str, np.ndarray]) -> str:
    """Auto-detect 'charged', 'springs', or 'gravity' from node/edge features."""
    h = traj["h"].reshape(-1)
    unique_h = set(np.round(h, 3).tolist())
    if unique_h.issubset({-1.0, 1.0}) and (-1.0 in unique_h):
        return "charged"
    if np.allclose(h, 0.0):
        return "springs"
    ea = traj.get("edge_attr")
    if ea is not None and np.allclose(ea, 0.0):
        return "gravity"
    return "charged"


def get_particle_colors(h: np.ndarray, sim_type: str) -> List[str]:
    """Return a color per particle: red/blue for charged (+1/-1), distinct palette otherwise."""
    N = h.shape[0]
    if sim_type == "charged":
        charges = h.reshape(-1)
        return ["#D62728" if c >= 0 else "#1F77B4" for c in charges]
    cmap = plt.get_cmap("tab10")
    return [matplotlib.colors.to_hex(cmap(i % 10)) for i in range(N)]


def get_spring_pairs(traj: Dict[str, np.ndarray]) -> List[Tuple[int, int]]:
    """Return undirected (i, j) pairs connected by a spring (edge_attr > 0.5)."""
    ei = traj["edge_index"]
    ea = traj.get("edge_attr")
    if ei is None or ea is None or ei.shape[1] == 0:
        return []
    ea_flat = ea.reshape(-1)
    pairs = set()
    for k in range(ei.shape[1]):
        if ea_flat[k] > 0.5:
            u, v = int(ei[0, k]), int(ei[1, k])
            if u < v:
                pairs.add((u, v))
    return sorted(pairs)


# Helpers

def compute_ade_fde(x_pred: np.ndarray, x_gt: np.ndarray, cond_mask: np.ndarray) -> Tuple[float, float]:
    """Compute ADE and FDE over the predicted (~cond_mask) frames. Inputs: [N, 3, T]."""
    pred_mask = ~cond_mask
    if not np.any(pred_mask):
        pred_mask = np.ones(x_gt.shape[-1], dtype=bool)
    diff = x_pred[:, :, pred_mask] - x_gt[:, :, pred_mask]  # [N, 3, T_p]
    dist = np.linalg.norm(diff, axis=1)                     # [N, T_p]
    ade = float(dist.mean())
    fde = float(dist[:, -1].mean())
    return ade, fde


def set_equal_3d_limits(ax, *arrays: np.ndarray, pad_ratio: float = 0.12) -> None:
    """Set equal-aspect cubic 3D limits across one or more [N, 3, T] arrays."""
    pts = np.concatenate([a.transpose(0, 2, 1).reshape(-1, 3) for a in arrays], axis=0)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = 0.5 * (lo + hi)
    half_span = max(float(np.max(hi - lo)) * 0.5, 1e-3) * (1.0 + pad_ratio)
    ax.set_xlim(center[0] - half_span, center[0] + half_span)
    ax.set_ylim(center[1] - half_span, center[1] + half_span)
    ax.set_zlim(center[2] - half_span, center[2] + half_span)
    ax.set_box_aspect([1.0, 1.0, 1.0])


def style_3d_axis(ax, elev: float = 22, azim: float = -55) -> None:
    ax.view_init(elev=elev, azim=azim)
    ax.xaxis.pane.fill = True
    ax.yaxis.pane.fill = True
    ax.zaxis.pane.fill = True
    ax.xaxis.pane.set_facecolor((0.97, 0.97, 0.98, 1.0))
    ax.yaxis.pane.set_facecolor((0.95, 0.96, 0.98, 1.0))
    ax.zaxis.pane.set_facecolor((0.93, 0.94, 0.96, 1.0))
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax.tick_params(labelsize=7, pad=1)
    ax.set_xlabel("X", fontsize=7, labelpad=1)
    ax.set_ylabel("Y", fontsize=7, labelpad=1)
    ax.set_zlabel("Z", fontsize=7, labelpad=1)


def plot_single_cond(ax, traj: Dict[str, np.ndarray], cond_mask: np.ndarray, sim_type: str,
                     elev: float = 22, azim: float = -55) -> None:
    """Plot GT (dashed) vs. Prediction (solid) on the same 3D axis."""
    x_gt = traj["x_gt"]      # [N, 3, T]
    x_pred = traj["x_pred"]  # [N, 3, T]
    N, _, T = x_gt.shape
    colors = get_particle_colors(traj["h"], sim_type)
    cond_idx = np.nonzero(cond_mask)[0]

    for i in range(N):
        c = colors[i]
        ax.plot(x_gt[i, 0], x_gt[i, 1], x_gt[i, 2],
                color=c, linestyle="--", linewidth=1.3, alpha=0.65)
        ax.plot(x_pred[i, 0], x_pred[i, 1], x_pred[i, 2],
                color=c, linestyle="-", linewidth=1.9, alpha=0.92)
        if len(cond_idx) > 0:
            splits = np.where(np.diff(cond_idx) > 1)[0] + 1
            for seg in np.split(cond_idx, splits):
                ax.plot(x_gt[i, 0, seg], x_gt[i, 1, seg], x_gt[i, 2, seg],
                        color="#222222", linestyle="-", linewidth=2.6, alpha=0.30)

        ax.scatter(x_gt[i, 0, 0], x_gt[i, 1, 0], x_gt[i, 2, 0],
                   facecolors="white", edgecolors=c, s=26, linewidths=1.2, zorder=5)
        ax.scatter(x_gt[i, 0, -1], x_gt[i, 1, -1], x_gt[i, 2, -1],
                   color=c, marker="x", s=34, linewidths=1.4, zorder=6)
        ax.scatter(x_pred[i, 0, -1], x_pred[i, 1, -1], x_pred[i, 2, -1],
                   color=c, marker="o", s=34, edgecolors="black", linewidths=0.5, zorder=7)

    if sim_type == "springs":
        for u, v in get_spring_pairs(traj):
            ax.plot([x_pred[u, 0, -1], x_pred[v, 0, -1]],
                    [x_pred[u, 1, -1], x_pred[v, 1, -1]],
                    [x_pred[u, 2, -1], x_pred[v, 2, -1]],
                    color="#555555", linestyle=":", linewidth=1.0, alpha=0.7)

    ade, fde = compute_ade_fde(x_pred, x_gt, cond_mask)
    set_equal_3d_limits(ax, x_gt, x_pred)
    style_3d_axis(ax, elev=elev, azim=azim)
    ax.set_title(f"Sys #{traj['system_id']}  |  ADE {ade:.3f}  FDE {fde:.3f}", fontsize=8.5, pad=4)


def plot_single_traj(ax, x: np.ndarray, traj: Dict[str, np.ndarray], sim_type: str,
                     title: str, elev: float = 22, azim: float = -55) -> None:
    """Plot a single [N, 3, T] trajectory (used for unconditional GT vs. Generated rows)."""
    N = x.shape[0]
    colors = get_particle_colors(traj["h"], sim_type)
    for i in range(N):
        c = colors[i]
        ax.plot(x[i, 0], x[i, 1], x[i, 2], color=c, linewidth=1.8, alpha=0.9)
        ax.scatter(x[i, 0, 0], x[i, 1, 0], x[i, 2, 0],
                   facecolors="white", edgecolors=c, s=24, linewidths=1.2, zorder=5)
        ax.scatter(x[i, 0, -1], x[i, 1, -1], x[i, 2, -1],
                   color=c, marker="o", s=34, edgecolors="black", linewidths=0.5, zorder=6)

    if sim_type == "springs":
        for u, v in get_spring_pairs(traj):
            ax.plot([x[u, 0, -1], x[v, 0, -1]],
                    [x[u, 1, -1], x[v, 1, -1]],
                    [x[u, 2, -1], x[v, 2, -1]],
                    color="#555555", linestyle=":", linewidth=1.0, alpha=0.7)

    set_equal_3d_limits(ax, x)
    style_3d_axis(ax, elev=elev, azim=azim)
    ax.set_title(title, fontsize=8.5, pad=4)


def save_cond_grid(trajs: List[Dict[str, np.ndarray]], cond_mask: np.ndarray, sim_type: str,
                   out_path: str, model_label: str = "GeoTDM", cols: int = 3,
                   elev: float = 22, azim: float = -55) -> None:
    n = len(trajs)
    cols = min(cols, n)
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(4.4 * cols, 4.1 * rows), dpi=180)

    for idx, traj in enumerate(trajs):
        ax = fig.add_subplot(rows, cols, idx + 1, projection="3d")
        plot_single_cond(ax, traj, cond_mask, sim_type, elev=elev, azim=azim)

    legend_handles = [
        Line2D([0], [0], color="#333333", lw=1.9, ls="-", label=f"{model_label} Pred"),
        Line2D([0], [0], color="#333333", lw=1.3, ls="--", label="Ground Truth"),
        Line2D([0], [0], color="#222222", lw=3.0, alpha=0.35, label="Conditioning"),
        Line2D([0], [0], color="black", marker="o", mfc="white", ls="None", ms=5, label="Start (t=0)"),
        Line2D([0], [0], color="black", marker="o", ls="None", ms=5, label="Pred End"),
        Line2D([0], [0], color="black", marker="x", ls="None", ms=5, label="GT End"),
    ]
    if sim_type == "charged":
        legend_handles.extend([
            Line2D([0], [0], color="#D62728", lw=2.2, label="Charge +1"),
            Line2D([0], [0], color="#1F77B4", lw=2.2, label="Charge -1"),
        ])

    fig.suptitle(f"{model_label} — Conditional Trajectories ({sim_type})", fontsize=12, fontweight="bold", y=0.99)
    fig.legend(handles=legend_handles, loc="lower center", ncol=min(len(legend_handles), 4),
               frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.09, wspace=0.06, hspace=0.14)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved conditional grid to {out_path}")


def save_uncond_grid(trajs: List[Dict[str, np.ndarray]], sim_type: str,
                     out_path: str, model_label: str = "GeoTDM",
                     elev: float = 22, azim: float = -55) -> None:
    """Two-row layout: Row 1 = Ground Truth, Row 2 = Generated."""
    n = len(trajs)
    fig = plt.figure(figsize=(3.8 * n, 7.4), dpi=180)
    short_label = model_label.split("(")[0].strip()

    for idx, traj in enumerate(trajs):
        ax_gt = fig.add_subplot(2, n, idx + 1, projection="3d")
        plot_single_traj(ax_gt, traj["x_gt"], traj, sim_type,
                         title=f"GT #{traj['system_id']}", elev=elev, azim=azim)

        ax_gen = fig.add_subplot(2, n, n + idx + 1, projection="3d")
        plot_single_traj(ax_gen, traj["x_pred"], traj, sim_type,
                         title=f"{short_label} #{traj['system_id']}", elev=elev, azim=azim)

    legend_handles = [
        Line2D([0], [0], color="black", marker="o", mfc="white", ls="None", ms=5, label="Start (t=0)"),
        Line2D([0], [0], color="black", marker="o", ls="None", ms=5, label="End (t=T-1)"),
    ]
    if sim_type == "charged":
        legend_handles.extend([
            Line2D([0], [0], color="#D62728", lw=2.2, label="Charge +1"),
            Line2D([0], [0], color="#1F77B4", lw=2.2, label="Charge -1"),
        ])

    fig.suptitle(f"{model_label} — Unconditional Generation vs. Ground Truth ({sim_type})",
                 fontsize=12, fontweight="bold", y=0.99)
    fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles),
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.07, wspace=0.04, hspace=0.14)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved unconditional grid to {out_path}")


def save_animation(traj: Dict[str, np.ndarray], mode: str, cond_mask: np.ndarray, sim_type: str,
                   out_path: str, model_label: str = "GeoTDM", fps: int = 8,
                   elev: float = 22, azim: float = -55, rotate_cam: bool = False) -> None:
    """Save a 3D animated GIF of a single trajectory."""
    x_gt = traj["x_gt"]      # [N, 3, T]
    x_pred = traj["x_pred"]  # [N, 3, T]
    N, _, T = x_gt.shape
    colors = get_particle_colors(traj["h"], sim_type)
    spring_pairs = get_spring_pairs(traj) if sim_type == "springs" else []

    if mode == "cond":
        fig = plt.figure(figsize=(6.2, 5.8), dpi=130)
        ax = fig.add_subplot(111, projection="3d")
        set_equal_3d_limits(ax, x_gt, x_pred)
        style_3d_axis(ax, elev=elev, azim=azim)
        ade, fde = compute_ade_fde(x_pred, x_gt, cond_mask)

        gt_lines = [ax.plot([], [], [], color=colors[i], ls="--", lw=1.4, alpha=0.65)[0] for i in range(N)]
        pred_lines = [ax.plot([], [], [], color=colors[i], ls="-", lw=2.1, alpha=0.95)[0] for i in range(N)]
        gt_pts = [ax.plot([], [], [], color=colors[i], marker="x", ms=6, ls="None")[0] for i in range(N)]
        pred_pts = [ax.plot([], [], [], color=colors[i], marker="o", ms=7, mec="black", mew=0.6, ls="None")[0] for i in range(N)]
        spring_lines = [ax.plot([], [], [], color="#555555", ls=":", lw=1.1, alpha=0.75)[0] for _ in spring_pairs]
        title_txt = ax.set_title("", fontsize=9.5, pad=6)

        def update(t):
            phase = "COND" if cond_mask[t] else "PRED"
            title_txt.set_text(
                f"{model_label}  |  Sys #{traj['system_id']}  |  Frame {t + 1}/{T} [{phase}]\n"
                f"ADE {ade:.3f}  FDE {fde:.3f}"
            )
            for i in range(N):
                gt_lines[i].set_data(x_gt[i, 0, :t + 1], x_gt[i, 1, :t + 1])
                gt_lines[i].set_3d_properties(x_gt[i, 2, :t + 1])
                pred_lines[i].set_data(x_pred[i, 0, :t + 1], x_pred[i, 1, :t + 1])
                pred_lines[i].set_3d_properties(x_pred[i, 2, :t + 1])

                gt_pts[i].set_data([x_gt[i, 0, t]], [x_gt[i, 1, t]])
                gt_pts[i].set_3d_properties([x_gt[i, 2, t]])
                pred_pts[i].set_data([x_pred[i, 0, t]], [x_pred[i, 1, t]])
                pred_pts[i].set_3d_properties([x_pred[i, 2, t]])
            for line, (u, v) in zip(spring_lines, spring_pairs):
                line.set_data([x_pred[u, 0, t], x_pred[v, 0, t]], [x_pred[u, 1, t], x_pred[v, 1, t]])
                line.set_3d_properties([x_pred[u, 2, t], x_pred[v, 2, t]])
            if rotate_cam:
                ax.view_init(elev=elev, azim=azim + t * (90.0 / max(T, 1)))
            return gt_lines + pred_lines + gt_pts + pred_pts + spring_lines

    else:
        fig = plt.figure(figsize=(10.5, 5.0), dpi=130)
        ax_l = fig.add_subplot(121, projection="3d")
        ax_r = fig.add_subplot(122, projection="3d")
        set_equal_3d_limits(ax_l, x_gt)
        set_equal_3d_limits(ax_r, x_pred)
        style_3d_axis(ax_l, elev=elev, azim=azim)
        style_3d_axis(ax_r, elev=elev, azim=azim)
        ax_l.set_title(f"Ground Truth (Sys #{traj['system_id']})", fontsize=10)
        ax_r.set_title(f"{model_label} (Sys #{traj['system_id']})", fontsize=10)
        sup = fig.suptitle("", fontsize=11, fontweight="bold")

        l_lines = [ax_l.plot([], [], [], color=colors[i], lw=2.0, alpha=0.9)[0] for i in range(N)]
        r_lines = [ax_r.plot([], [], [], color=colors[i], lw=2.0, alpha=0.9)[0] for i in range(N)]
        l_pts = [ax_l.plot([], [], [], color=colors[i], marker="o", ms=7, mec="black", mew=0.6, ls="None")[0] for i in range(N)]
        r_pts = [ax_r.plot([], [], [], color=colors[i], marker="o", ms=7, mec="black", mew=0.6, ls="None")[0] for i in range(N)]
        l_spr = [ax_l.plot([], [], [], color="#555555", ls=":", lw=1.1, alpha=0.75)[0] for _ in spring_pairs]
        r_spr = [ax_r.plot([], [], [], color="#555555", ls=":", lw=1.1, alpha=0.75)[0] for _ in spring_pairs]

        def update(t):
            sup.set_text(f"Frame {t + 1}/{T} ({sim_type})")
            for i in range(N):
                l_lines[i].set_data(x_gt[i, 0, :t + 1], x_gt[i, 1, :t + 1])
                l_lines[i].set_3d_properties(x_gt[i, 2, :t + 1])
                r_lines[i].set_data(x_pred[i, 0, :t + 1], x_pred[i, 1, :t + 1])
                r_lines[i].set_3d_properties(x_pred[i, 2, :t + 1])
                l_pts[i].set_data([x_gt[i, 0, t]], [x_gt[i, 1, t]])
                l_pts[i].set_3d_properties([x_gt[i, 2, t]])
                r_pts[i].set_data([x_pred[i, 0, t]], [x_pred[i, 1, t]])
                r_pts[i].set_3d_properties([x_pred[i, 2, t]])
            for line, (u, v) in zip(l_spr, spring_pairs):
                line.set_data([x_gt[u, 0, t], x_gt[v, 0, t]], [x_gt[u, 1, t], x_gt[v, 1, t]])
                line.set_3d_properties([x_gt[u, 2, t], x_gt[v, 2, t]])
            for line, (u, v) in zip(r_spr, spring_pairs):
                line.set_data([x_pred[u, 0, t], x_pred[v, 0, t]], [x_pred[u, 1, t], x_pred[v, 1, t]])
                line.set_3d_properties([x_pred[u, 2, t], x_pred[v, 2, t]])
            if rotate_cam:
                az = azim + t * (90.0 / max(T, 1))
                ax_l.view_init(elev=elev, azim=az)
                ax_r.view_init(elev=elev, azim=az)
            return l_lines + r_lines + l_pts + r_pts + l_spr + r_spr

    anim = FuncAnimation(fig, update, frames=T, interval=1000 // max(fps, 1), blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"Saved animation to {out_path}")


# High-level API

def visualize_samples_pkl(
    samples_pkl: str,
    out_dir: str,
    mode: str = "cond",
    model_label: str = "GeoTDM",
    sim: str = "auto",
    cond_intervals: str = "0:10",
    indices: Optional[List[int]] = None,
    num_samples: int = 6,
    cols: int = 3,
    save_anim: bool = True,
    num_anims: Optional[int] = None,
    fps: int = 8,
    elev: float = 22.0,
    azim: float = -55.0,
    rotate_cam: bool = False,
) -> None:
    """Render static grid PNG and animated GIFs for all plotted trajectories."""
    os.makedirs(out_dir, exist_ok=True)
    need = None if indices is not None else num_samples
    all_trajs = unpack_samples_pkl(samples_pkl, max_samples=need)
    trajs = [all_trajs[i] for i in indices] if indices is not None else all_trajs[:num_samples]
    _render_trajs(
        trajs=trajs,
        out_dir=out_dir,
        mode=mode,
        model_label=model_label,
        sim=sim,
        cond_intervals=cond_intervals,
        cols=cols,
        save_anim=save_anim,
        num_anims=num_anims,
        fps=fps,
        elev=elev,
        azim=azim,
        rotate_cam=rotate_cam,
    )


def _render_trajs(
    trajs: List[Dict[str, np.ndarray]],
    out_dir: str,
    mode: str,
    model_label: str,
    sim: str,
    cond_intervals: str,
    cols: int,
    save_anim: bool,
    num_anims: Optional[int],
    fps: int,
    elev: float,
    azim: float,
    rotate_cam: bool,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    sim_type = infer_sim_type(trajs[0]) if sim == "auto" else sim
    T = trajs[0]["x_gt"].shape[-1]
    cond_mask = parse_cond_intervals(cond_intervals, T) if mode == "cond" else np.zeros(T, dtype=bool)

    print(f"Rendering {len(trajs)} trajectories | label={model_label} | mode={mode} | sim={sim_type} | T={T}")

    if mode == "cond":
        save_cond_grid(
            trajs, cond_mask, sim_type,
            out_path=os.path.join(out_dir, f"cond_grid_{sim_type}.png"),
            model_label=model_label, cols=cols, elev=elev, azim=azim,
        )
    else:
        save_uncond_grid(
            trajs, sim_type,
            out_path=os.path.join(out_dir, f"uncond_grid_{sim_type}.png"),
            model_label=model_label, elev=elev, azim=azim,
        )

    if save_anim:
        n_anim = len(trajs) if num_anims is None else min(num_anims, len(trajs))
        for k in range(n_anim):
            t_item = trajs[k]
            gif_path = os.path.join(out_dir, f"{mode}_sys{t_item['system_id']}_{sim_type}.gif")
            save_animation(
                t_item, mode, cond_mask, sim_type, gif_path,
                model_label=model_label, fps=fps, elev=elev, azim=azim, rotate_cam=rotate_cam,
            )


# Synthetic demo

def make_demo_trajs(num_samples: int = 6, T: int = 30, N: int = 5, seed: int = 42) -> List[Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    t_grid = np.linspace(0.0, 2.2, T)
    trajs = []
    for s in range(num_samples):
        charges = rng.choice([-1.0, 1.0], size=(N, 1))
        x_gt = np.zeros((N, 3, T), dtype=np.float32)
        for i in range(N):
            p0 = rng.normal(0, 1.0, size=3)
            v0 = rng.normal(0, 0.7, size=3)
            acc = rng.normal(0, 0.35, size=3) * charges[i, 0]
            x_gt[i] = p0[:, None] + v0[:, None] * t_grid[None, :] + 0.5 * acc[:, None] * (t_grid[None, :] ** 2)
        x_pred = x_gt.copy()
        drift = rng.normal(0, 0.08, size=(N, 3, 1)) * np.clip((t_grid - t_grid[9]) / (t_grid[-1] - t_grid[9]), 0, 1)[None, None, :]
        x_pred += drift.astype(np.float32)
        trajs.append({
            "x_gt": x_gt,
            "x_pred": x_pred,
            "h": charges.astype(np.float32),
            "edge_index": np.zeros((2, 0), dtype=np.int64),
            "edge_attr": None,
            "system_id": s,
        })
    return trajs


def main():
    parser = argparse.ArgumentParser(description="3D Visualizer for GeoTDM / GeoTFM N-body trajectories")
    parser.add_argument("--samples_pkl", type=str, default=None, help="Path to samples.pkl")
    parser.add_argument("--mode", type=str, choices=["cond", "uncond"], default="cond")
    parser.add_argument("--model_label", type=str, default="GeoTDM",
                        help="Label for titles/legends, e.g. 'GeoTFM (Midpoint, 40 NFE)'")
    parser.add_argument("--sim", type=str, choices=["auto", "charged", "springs", "gravity"], default="auto")
    parser.add_argument("--cond_intervals", type=str, default="0:10")
    parser.add_argument("--indices", type=str, default=None, help="Comma-separated indices, e.g. '0,1,2,3,4,5'")
    parser.add_argument("--num_samples", type=int, default=6)
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--out_dir", type=str, default="viz_nbody")
    parser.add_argument("--save_anim", action="store_true", help="Export animated 3D GIFs for plotted trajectories")
    parser.add_argument("--num_anims", type=int, default=None,
                        help="Number of GIFs to export (default: all trajectories shown in the grid)")
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--elev", type=float, default=22.0)
    parser.add_argument("--azim", type=float, default=-55.0)
    parser.add_argument("--rotate_cam", action="store_true")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    indices = [int(i.strip()) for i in args.indices.split(",") if i.strip()] if args.indices else None

    if args.demo:
        all_trajs = make_demo_trajs(num_samples=max(args.num_samples, 6))
        trajs = [all_trajs[i] for i in indices] if indices is not None else all_trajs[:args.num_samples]
        _render_trajs(
            trajs=trajs, out_dir=args.out_dir, mode=args.mode, model_label=args.model_label,
            sim=args.sim, cond_intervals=args.cond_intervals, cols=args.cols,
            save_anim=args.save_anim, num_anims=args.num_anims, fps=args.fps,
            elev=args.elev, azim=args.azim, rotate_cam=args.rotate_cam,
        )
    else:
        if args.samples_pkl is None:
            raise ValueError("Provide --samples_pkl or pass --demo for synthetic test.")
        visualize_samples_pkl(
            samples_pkl=args.samples_pkl, out_dir=args.out_dir, mode=args.mode,
            model_label=args.model_label, sim=args.sim, cond_intervals=args.cond_intervals,
            indices=indices, num_samples=args.num_samples, cols=args.cols,
            save_anim=args.save_anim, num_anims=args.num_anims, fps=args.fps,
            elev=args.elev, azim=args.azim, rotate_cam=args.rotate_cam,
        )


if __name__ == "__main__":
    main()
