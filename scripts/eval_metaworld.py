"""
Closed-loop CEM-planning evaluation of a trained LeWM JEPA on Metaworld.

Pipeline:
  1. For each eval episode, run an expert policy in Metaworld for `episode_length`
     env steps and snapshot `num_goals` evenly-spaced goal frames + proprios.
  2. Reset the env to the same seed and run the JEPA-CEM planner against goal_1.
     When the EE position gets within `goal_threshold` of goal_k's proprio (or
     the per-goal step budget runs out), advance to goal_{k+1}.
  3. Episode ends when all goals are processed or `eval_budget` env steps elapse.
  4. Save GIFs and aggregate metrics (subgoal completion rate, task success).

The script bypasses `JEPA.get_cost` and calls `model.encode` / `model.predict`
directly, so the cost function is explicit and matches the training setup.

Usage:
    python scripts/eval_metaworld.py \
        --ckpt .stable-wm/lewm_epoch_6_object.ckpt \
        --dataset-h5 .stable-wm/metaworld_pickplace.h5 \
        --env-name pick-place-v3 \
        --env-cameras topview front gripperPOV \
        --num-eval 20 --episode-length 60 --num-goals 5 \
        --goal-threshold 0.05 --eval-budget 90 \
        --history-size 3 --horizon 5 --frameskip 3 \
        --cem-samples 300 --cem-topk 30 --cem-iters 5 \
        --seed 42 --output-dir outputs/eval_metaworld

The number and order of --env-cameras must match model.camera_keys (the keys
the JEPA was trained on, e.g. pixels_topview, pixels_front, pixels_gripperPOV).
"""

import os
os.environ["MUJOCO_GL"] = "egl"
os.environ["EGL_LOG_LEVEL"] = "fatal"
import warnings
warnings.filterwarnings("ignore", message="Constant.*may be too high")

import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import h5py
import imageio
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "Metaworld"))

import metaworld  # noqa: F401  (registers envs)
import mujoco
from metaworld.policies import (
    SawyerPickPlaceV3Policy,
    SawyerDrawerOpenV3Policy,
    SawyerDrawerCloseV3Policy,
    SawyerDoorOpenV3Policy,
    SawyerDoorCloseV3Policy,
    SawyerButtonPressV3Policy,
)

EXPERT_POLICIES = {
    "pick-place-v3": SawyerPickPlaceV3Policy,
    "drawer-open-v3": SawyerDrawerOpenV3Policy,
    "drawer-close-v3": SawyerDrawerCloseV3Policy,
    "door-open-v3": SawyerDoorOpenV3Policy,
    "door-close-v3": SawyerDoorCloseV3Policy,
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ── preprocessing ──────────────────────────────────────────────────────────

def preprocess_image(img_uint8: np.ndarray) -> np.ndarray:
    """uint8 (H, W, 3) -> float32 (3, H, W) ImageNet-normalized."""
    img = img_uint8.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return img.transpose(2, 0, 1)


def compute_action_stats(h5_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Replicate train.get_column_normalizer for the 'action' column."""
    with h5py.File(h5_path, "r") as f:
        actions = f["action"][:]
    mask = ~np.isnan(actions).any(axis=1)
    actions = actions[mask]
    mean = actions.mean(0).astype(np.float32)
    std = actions.std(0).astype(np.float32)
    std = np.maximum(std, 1e-6)
    return mean, std


# ── goal collection ────────────────────────────────────────────────────────

class MultiCamWrapper(gym.ObservationWrapper):
    """Render multiple named cameras per step; expose them as a dict.

    obs = {
        "proprio": (7,) float32,
        "images":  {cam_name: (H,W,3) uint8 for cam_name in camera_names},
        "original_obs": (...,) float32,  # for the scripted expert policy
    }
    """

    def __init__(self, env, image_size: int, camera_names: list[str]):
        super().__init__(env)
        self.image_size = int(image_size)
        self.camera_names = list(camera_names)
        self._renderer = mujoco.Renderer(
            self.env.unwrapped.model,
            height=self.image_size,
            width=self.image_size,
        )
        self._cam_ids = {n: self._cam_id(n) for n in self.camera_names}

    def _cam_id(self, name: str) -> int:
        m = self.env.unwrapped.model
        for cid in range(m.ncam):
            if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, cid) == name:
                return cid
        raise ValueError(f"Camera '{name}' not found.")

    def _render_all(self) -> dict[str, np.ndarray]:
        data = self.env.unwrapped.data
        imgs = {}
        for name, cid in self._cam_ids.items():
            self._renderer.update_scene(data, camera=cid)
            imgs[name] = self._renderer.render().copy().astype(np.uint8)
        return imgs

    def observation(self, obs):
        hand_pos = np.asarray(obs[:3], dtype=np.float32)
        hand_vel = np.asarray(obs[18:21], dtype=np.float32)
        gripper = np.asarray([obs[3]], dtype=np.float32)
        proprio = np.concatenate([hand_pos, hand_vel, gripper])
        original_obs = np.concatenate([obs[:18], obs[21:39], obs[42:]])
        return {
            "proprio": proprio,
            "images": self._render_all(),
            "original_obs": original_obs,
        }


def make_env(env_name: str, image_size: int, camera_names: list[str]) -> gym.Env:
    env = gym.make(
        "Meta-World/MT1",
        env_name=env_name,
        render_mode="rgb_array",
        camera_name=camera_names[0],
    )
    return MultiCamWrapper(env, image_size=image_size, camera_names=camera_names)


def snapshot_state(env: gym.Env) -> dict:
    """Capture enough MuJoCo + env state to reconstruct the post-reset layout."""
    u = env.unwrapped
    snap = {
        "qpos": np.asarray(u.data.qpos).copy(),
        "qvel": np.asarray(u.data.qvel).copy(),
    }
    for attr in ("_target_pos", "obj_init_pos", "init_tcp",
                 "init_left_pad", "init_right_pad", "obj_init_angle",
                 "objHeight", "heightTarget", "maxPlacingDist", "maxPushDist"):
        v = getattr(u, attr, None)
        snap[attr] = np.asarray(v).copy() if isinstance(v, np.ndarray) else v
    return snap


def restore_state(env: gym.Env, snap: dict) -> None:
    """Restore the env to a snapshot taken with `snapshot_state`."""
    import mujoco
    u = env.unwrapped
    for attr in ("_target_pos", "obj_init_pos", "init_tcp",
                 "init_left_pad", "init_right_pad", "obj_init_angle",
                 "objHeight", "heightTarget", "maxPlacingDist", "maxPushDist"):
        v = snap.get(attr)
        if v is not None:
            setattr(u, attr, np.asarray(v).copy() if isinstance(v, np.ndarray) else v)
    if snap.get("_target_pos") is not None:
        try:
            u.model.site("goal").pos = snap["_target_pos"]
        except Exception:
            pass
    if hasattr(u, "set_state"):
        u.set_state(snap["qpos"], snap["qvel"])
    else:
        u.data.qpos[:] = snap["qpos"]
        u.data.qvel[:] = snap["qvel"]
        mujoco.mj_forward(u.model, u.data)


def _copy_images(images: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v.copy() for k, v in images.items()}


def collect_goals(
    env_name: str,
    env_cameras: list[str],
    seed: int,
    episode_length: int,
    num_goals: int,
    image_size: int,
) -> tuple[list[dict], dict, list[np.ndarray]]:
    """Roll out the expert; return goals, post-reset state snapshot, and all frames."""
    env = make_env(env_name, image_size, camera_names=env_cameras)
    primary_cam = env_cameras[0]
    policy_cls = EXPERT_POLICIES.get(env_name)
    if policy_cls is None:
        raise NotImplementedError(
            f"No expert policy for '{env_name}'. Add it to EXPERT_POLICIES."
        )
    policy = policy_cls()

    obs, _ = env.reset(seed=seed)
    snap = snapshot_state(env)
    if hasattr(policy, "reset"):
        policy.reset()

    goal_steps = sorted({
        max(0, round(k * episode_length / num_goals) - 1)
        for k in range(1, num_goals + 1)
    })
    goals: list[dict] = []
    grasp_goal: dict | None = None
    expert_frames: list[np.ndarray] = [obs["images"][primary_cam].copy()]
    last_obs = obs
    for t in range(episode_length):
        action = policy.get_action(obs["original_obs"])
        obs, _, terminated, truncated, info = env.step(action)
        last_obs = obs
        expert_frames.append(obs["images"][primary_cam].copy())
        # First frame where the expert has actually grasped+lifted the object.
        if grasp_goal is None and float(info.get("grasp_success", 0.0)) > 0.5:
            grasp_goal = {
                "images": _copy_images(obs["images"]),
                "proprio": obs["proprio"].copy(),
                "step": t,
                "label": "grasp",
            }
            print(f"  [expert] grasp detected at step {t}")
        if t in goal_steps:
            goals.append({
                "images": _copy_images(obs["images"]),
                "proprio": obs["proprio"].copy(),
                "step": t,
                "label": f"g{len(goals) + 1}",
            })
        if terminated or truncated:
            break
    env.close()

    while len(goals) < num_goals:
        goals.append({
            "images": _copy_images(last_obs["images"]),
            "proprio": last_obs["proprio"].copy(),
            "step": episode_length - 1,
            "label": f"g{len(goals) + 1}",
        })

    # Splice the grasp goal into the schedule in chronological order.
    if grasp_goal is not None:
        goals = sorted(goals + [grasp_goal], key=lambda g: g["step"])
    else:
        print("  [expert] grasp NOT detected in this episode (rare); proceeding without grasp subgoal.")

    schedule = ", ".join(f"{g['label']}@{g['step']}" for g in goals)
    print(f"  [expert] goal schedule: {schedule}")

    return goals, snap, expert_frames


# ── planner ────────────────────────────────────────────────────────────────

def _encode_and_fuse(model, pixels_per_view: list[torch.Tensor]) -> torch.Tensor:
    """Run model.encoder on each view and apply view fusion + projector.

    Each entry in pixels_per_view: (N, C, H, W). Returns (N, D).
    """
    cls_per_view = [model._encode_pixels(p) for p in pixels_per_view]
    fused = model._fuse_views(cls_per_view)
    return model.projector(fused)


@torch.no_grad()
def score_candidates(
    model,
    history_pixels_per_view: list[torch.Tensor],   # V × (HS, C, H, W) preprocessed
    history_actions: torch.Tensor,                 # (HS, eff_A) normalized
    goal_pixels_per_view: list[torch.Tensor],      # V × (C, H, W) preprocessed
    candidates_future: torch.Tensor,               # (S, horizon, eff_A) normalized
    history_size: int,
) -> torch.Tensor:
    """Score action candidates by MSE in latent space against the goal frame.

    Replicates JEPA.encode + JEPA.rollout + criterion explicitly so we can
    reuse encoded history/goal across all candidates without per-call recompute.
    """
    S, horizon, eff_A = candidates_future.shape
    HS = history_size
    device = history_actions.device

    # --- Encode goal once (per-view fused) ---
    goal_emb = _encode_and_fuse(
        model, [g.unsqueeze(0) for g in goal_pixels_per_view]
    )  # (1, D)

    # --- Encode history once (per-view fused) ---
    hist_emb = _encode_and_fuse(model, history_pixels_per_view)  # (HS, D)
    D = hist_emb.shape[-1]

    # --- Replicate to S samples ---
    emb = hist_emb.unsqueeze(0).expand(S, HS, D).contiguous()  # (S, HS, D)

    # full action sequence per sample = history actions + candidate future
    hist_act = history_actions.unsqueeze(0).expand(S, HS, eff_A)  # (S, HS, eff_A)
    full_actions = torch.cat([hist_act, candidates_future], dim=1)  # (S, HS+horizon, eff_A)

    # --- Autoregressive rollout, mirroring JEPA.rollout ---
    for t in range(horizon):
        # predictor sees last HS embeddings + corresponding HS actions
        emb_trunc = emb[:, -HS:]                                  # (S, HS, D)
        # actions aligned with emb_trunc: positions [t, t+HS) of full_actions
        act_window = full_actions[:, t:t + HS]                    # (S, HS, eff_A)
        act_window_emb = model.action_encoder(act_window)         # (S, HS, D)
        pred = model.predictor(emb_trunc, act_window_emb)         # (S, HS, D)
        pred_last = pred[:, -1:]                                  # (S, 1, D)
        pred_last = model.pred_proj(pred_last.reshape(-1, D)).reshape(S, 1, D)
        emb = torch.cat([emb, pred_last], dim=1)                  # (S, HS+t+1, D)

    final_pred = emb[:, -1, :]                                    # (S, D)
    cost = ((final_pred - goal_emb) ** 2).sum(dim=-1)             # (S,)
    return cost


@torch.no_grad()
def cem_plan(
    model,
    history_pixels_per_view: list[torch.Tensor],
    history_actions: torch.Tensor,
    goal_pixels_per_view: list[torch.Tensor],
    horizon: int,
    eff_action_dim: int,
    num_samples: int,
    topk: int,
    n_iters: int,
    history_size: int,
    init_mean: torch.Tensor | None = None,
    init_std: torch.Tensor | None = None,
    var_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Vanilla CEM in normalized action space. Returns (best_mean, best_std, best_cost)."""
    device = history_actions.device
    if init_mean is None:
        mean = torch.zeros(horizon, eff_action_dim, device=device)
    else:
        mean = init_mean.clone()
    if init_std is None:
        std = var_scale * torch.ones(horizon, eff_action_dim, device=device)
    else:
        std = init_std.clone()

    best_cost = float("inf")
    for _ in range(n_iters):
        noise = torch.randn(num_samples, horizon, eff_action_dim, device=device)
        candidates = mean.unsqueeze(0) + noise * std.unsqueeze(0)
        # Force first candidate = current mean (preserve incumbent)
        candidates[0] = mean

        costs = score_candidates(
            model,
            history_pixels_per_view,
            history_actions,
            goal_pixels_per_view,
            candidates,
            history_size,
        )
        topk_vals, topk_idx = torch.topk(costs, k=topk, dim=0, largest=False)
        elites = candidates[topk_idx]                  # (topk, horizon, eff_A)
        mean = elites.mean(0)
        std = elites.std(0).clamp_min(1e-3)
        best_cost = float(topk_vals.mean().item())

    return mean, std, best_cost


# ── eval loop ──────────────────────────────────────────────────────────────

def run_episode(
    model,
    env_name: str,
    env_cameras: list[str],
    seed: int,
    goals: list[dict],
    snap: dict,
    expert_frames: list[np.ndarray],
    args,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    device: str,
    save_path: Path | None = None,
) -> dict:
    """Run a single CEM-planning episode against the staged goals."""
    env = make_env(env_name, args.image_size, camera_names=env_cameras)
    primary_cam = env_cameras[0]
    env.reset(seed=seed)
    # Force the planner env to start from the exact same MuJoCo state the
    # expert started from, regardless of `initialise_region` randomness.
    restore_state(env, snap)
    raw_obs = env.unwrapped._get_obs()
    obs = env.observation(raw_obs)

    HS = args.history_size
    fs = args.frameskip
    raw_action_dim = env.action_space.shape[0]
    eff_A = fs * raw_action_dim

    # Initialize per-view history buffers by repeating the first frame.
    history_pixels_per_view: list[np.ndarray] = []
    for cam in env_cameras:
        img0 = preprocess_image(obs["images"][cam])
        history_pixels_per_view.append(np.tile(img0[None], (HS, 1, 1, 1)))  # (HS, C, H, W)
    history_actions = np.zeros((HS, eff_A), dtype=np.float32)  # normalized: 0 ≈ mean

    action_mean_eff = np.tile(action_mean, fs)
    action_std_eff = np.tile(action_std, fs)

    frames_for_gif: list[np.ndarray] = [obs["images"][primary_cam].copy()]
    per_goal_steps = [0] * len(goals)
    per_goal_success = [False] * len(goals)
    cur_goal = 0
    env_steps = 0
    final_proprio_dist = float("inf")
    task_success = False

    # CEM warm-start (across replans)
    plan_mean: torch.Tensor | None = None
    plan_std: torch.Tensor | None = None

    while env_steps < args.eval_budget and cur_goal < len(goals):
        goal_proprio = goals[cur_goal]["proprio"]
        goal_pix_per_view = [
            torch.from_numpy(preprocess_image(goals[cur_goal]["images"][cam]))
            .float()
            .to(device)
            for cam in env_cameras
        ]

        hp_per_view = [
            torch.from_numpy(hp_np).float().to(device)
            for hp_np in history_pixels_per_view
        ]
        ha = torch.from_numpy(history_actions).float().to(device)

        plan_mean, plan_std, cost = cem_plan(
            model,
            hp_per_view, ha, goal_pix_per_view,
            horizon=args.horizon,
            eff_action_dim=eff_A,
            num_samples=args.cem_samples,
            topk=args.cem_topk,
            n_iters=args.cem_iters,
            history_size=HS,
            init_mean=plan_mean,
            init_std=plan_std,
            var_scale=args.cem_var_scale,
        )

        # Execute the first macro action (= fs raw env steps) of the plan.
        macro_action_norm = plan_mean[0].detach().cpu().numpy()  # (eff_A,)
        macro_action_env = macro_action_norm * action_std_eff + action_mean_eff
        raw_actions = macro_action_env.reshape(fs, raw_action_dim)

        last_obs_images: dict[str, np.ndarray] | None = None
        for raw in raw_actions:
            raw = np.clip(raw, env.action_space.low, env.action_space.high)
            obs, reward, terminated, truncated, info = env.step(raw)
            last_obs_images = obs["images"]
            frames_for_gif.append(last_obs_images[primary_cam].copy())
            env_steps += 1
            per_goal_steps[cur_goal] += 1
            task_success = task_success or bool(info.get("success", False))
            if terminated or truncated:
                break

        # Update per-view history buffers (one new model-frame per camera).
        for i, cam in enumerate(env_cameras):
            new_frame = preprocess_image(last_obs_images[cam])[None]
            history_pixels_per_view[i] = np.concatenate(
                [history_pixels_per_view[i][1:], new_frame], axis=0
            )
        macro_action_norm_arr = macro_action_norm.astype(np.float32)
        history_actions = np.concatenate(
            [history_actions[1:], macro_action_norm_arr[None]], axis=0
        )

        # Advance CEM warm start by one macro step (shift left, append zero).
        plan_mean = torch.cat([plan_mean[1:], torch.zeros_like(plan_mean[:1])], dim=0)
        plan_std = torch.cat([plan_std[1:], torch.ones_like(plan_std[:1])], dim=0)

        # Subgoal advancement.
        cur_proprio = obs["proprio"]
        dist = float(np.linalg.norm(cur_proprio[:3] - goal_proprio[:3]))
        final_proprio_dist = dist
        per_goal_budget = max(1, args.eval_budget // len(goals))
        reached = dist < args.goal_threshold
        timed_out = per_goal_steps[cur_goal] >= per_goal_budget
        if reached or timed_out:
            per_goal_success[cur_goal] = reached
            label = goals[cur_goal].get("label", f"#{cur_goal}")
            status = "REACHED" if reached else "timeout"
            print(f"    [planner] subgoal {label} {status} "
                  f"(env_step={env_steps}, dist={dist:.3f}m)")
            cur_goal += 1
            # Reset CEM warm start when switching goals.
            plan_mean = None
            plan_std = None

        if terminated or truncated:
            break

    env.close()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        # Right panel = expert rollout, synced to the planner's wallclock step.
        # If the planner runs longer than the expert, freeze the last expert frame.
        composite = []
        last_expert = expert_frames[-1]
        for i, f in enumerate(frames_for_gif):
            ef = expert_frames[i] if i < len(expert_frames) else last_expert
            composite.append(np.concatenate([f, ef], axis=1))
        imageio.mimsave(str(save_path), composite, fps=15)

    grasp_idx = next(
        (i for i, g in enumerate(goals) if g.get("label") == "grasp"), None
    )
    grasp_subgoal_reached = (
        per_goal_success[grasp_idx] if grasp_idx is not None else None
    )

    return {
        "task_success": task_success,
        "subgoals_reached": int(sum(per_goal_success)),
        "per_subgoal_success": per_goal_success,
        "per_subgoal_labels": [g.get("label", f"#{i}") for i, g in enumerate(goals)],
        "per_subgoal_steps": per_goal_steps,
        "final_proprio_dist": final_proprio_dist,
        "env_steps": env_steps,
        "grasp_subgoal_present": grasp_idx is not None,
        "grasp_subgoal_reached": grasp_subgoal_reached,
    }


# ── CLI ────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True,
                   help="Path to *_object.ckpt (pickle of the trained JEPA module).")
    p.add_argument("--dataset-h5", type=Path, required=True,
                   help="HDF5 used for training (for action mean/std).")
    p.add_argument("--env-name", type=str, default="pick-place-v3")
    p.add_argument("--env-cameras", nargs="+", default=["topview", "front", "gripperPOV"],
                   help="Camera names rendered per step. Number and order must match "
                        "the camera_keys the JEPA was trained with.")
    p.add_argument("--num-eval", type=int, default=20)
    p.add_argument("--episode-length", type=int, default=60,
                   help="Length of the expert demo used to source goal frames.")
    p.add_argument("--num-goals", type=int, default=5,
                   help="Number of intermediate goal frames per episode.")
    p.add_argument("--goal-threshold", type=float, default=0.05,
                   help="EE-position L2 distance (meters) for subgoal completion.")
    p.add_argument("--eval-budget", type=int, default=None,
                   help="Max env steps per planning episode. If unset, computed "
                        "as episode_length * budget_multiplier.")
    p.add_argument("--budget-multiplier", type=float, default=2.0,
                   help="Used to derive --eval-budget from --episode-length when "
                        "--eval-budget is not explicitly set.")
    p.add_argument("--history-size", type=int, default=3)
    p.add_argument("--horizon", type=int, default=20,
                   help="CEM planning horizon in macro-steps.")
    p.add_argument("--frameskip", type=int, default=3,
                   help="Macro-step = `frameskip` raw env steps. Must match training.")
    p.add_argument("--cem-samples", type=int, default=300)
    p.add_argument("--cem-topk", type=int, default=30)
    p.add_argument("--cem-iters", type=int, default=5)
    p.add_argument("--cem-var-scale", type=float, default=1.0)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/eval_metaworld"))
    p.add_argument("--save-gifs", action="store_true",
                   help="Save per-episode side-by-side GIFs (rollout | active goal).")
    return p.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[eval] device: {device}")

    print(f"[eval] loading model: {args.ckpt}")
    model = torch.load(args.ckpt, weights_only=False, map_location=device)
    model = model.to(device).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)

    # Sanity check: model.camera_keys must match the cameras we'll render.
    expected_cams = [k.removeprefix("pixels_") for k in model.camera_keys]
    if expected_cams != list(args.env_cameras):
        raise ValueError(
            f"Camera mismatch: model was trained on {expected_cams} (in this order), "
            f"but --env-cameras={args.env_cameras}. They must match exactly."
        )

    print(f"[eval] computing action stats from: {args.dataset_h5}")
    action_mean, action_std = compute_action_stats(args.dataset_h5)
    print(f"[eval] action mean: {action_mean.tolist()}")
    print(f"[eval] action std : {action_std.tolist()}")

    if args.eval_budget is None:
        args.eval_budget = int(args.episode_length * args.budget_multiplier)
    print(f"[eval] eval_budget = {args.eval_budget} env steps "
          f"(episode_length={args.episode_length} × {args.budget_multiplier})")

    rng = np.random.default_rng(args.seed)
    seeds = rng.integers(0, 2**31 - 1, size=args.num_eval).tolist()

    all_results = []
    t0 = time.time()
    for i, ep_seed in enumerate(seeds):
        print(f"\n[eval] episode {i + 1}/{args.num_eval}  seed={ep_seed}")
        goals, snap, expert_frames = collect_goals(
            args.env_name, args.env_cameras, ep_seed, args.episode_length,
            args.num_goals, args.image_size,
        )
        gif_path = (
            args.output_dir / f"episode_{i:03d}.gif" if args.save_gifs else None
        )
        result = run_episode(
            model, args.env_name, args.env_cameras, ep_seed, goals, snap, expert_frames, args,
            action_mean, action_std, device, save_path=gif_path,
        )
        result["seed"] = int(ep_seed)
        all_results.append(result)
        print(
            f"  task_success={result['task_success']}  "
            f"subgoals={result['subgoals_reached']}/{args.num_goals}  "
            f"final_dist={result['final_proprio_dist']:.3f}m  "
            f"env_steps={result['env_steps']}"
        )

    elapsed = time.time() - t0
    n = len(all_results)
    grasp_episodes = [r for r in all_results if r.get("grasp_subgoal_present")]
    grasp_success_rate = (
        sum(bool(r["grasp_subgoal_reached"]) for r in grasp_episodes) / len(grasp_episodes)
        if grasp_episodes else None
    )
    summary = {
        "num_eval": n,
        "task_success_rate": sum(r["task_success"] for r in all_results) / n,
        "mean_subgoals_reached": sum(r["subgoals_reached"] for r in all_results) / n,
        "mean_final_proprio_dist": sum(r["final_proprio_dist"] for r in all_results) / n,
        "grasp_subgoal_present_count": len(grasp_episodes),
        "grasp_subgoal_success_rate": grasp_success_rate,
        "elapsed_seconds": elapsed,
    }
    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    out_json = args.output_dir / "results.json"
    with open(out_json, "w") as f:
        json.dump({"summary": summary, "episodes": all_results, "args": vars(args)},
                  f, indent=2, default=str)
    print(f"\n[eval] wrote results -> {out_json}")


if __name__ == "__main__":
    main()
