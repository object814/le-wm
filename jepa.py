"""JEPA Implementation"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v

class JEPA(nn.Module):

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
        camera_keys=("pixels",),
        fusion="linear",
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()

        self.camera_keys = tuple(camera_keys)
        self.fusion = fusion
        num_views = len(self.camera_keys)
        hidden_dim = encoder.config.hidden_size

        # Per-view identity embedding so the fusion layer knows which camera
        # each CLS token came from.
        if num_views > 1:
            self.view_emb = nn.Parameter(torch.zeros(num_views, hidden_dim))
        else:
            self.register_parameter("view_emb", None)

        if fusion == "linear" and num_views > 1:
            self.view_fuse = nn.Linear(num_views * hidden_dim, hidden_dim)
        elif fusion == "mean" or num_views == 1:
            self.view_fuse = None
        else:
            raise ValueError(
                f"Unknown fusion='{fusion}' for num_views={num_views}. "
                f"Expected 'linear' or 'mean'."
            )

    def _encode_pixels(self, pixels):
        """Encode a single (B*T, C, H, W) pixel tensor → CLS token (B*T, D)."""
        out = self.encoder(pixels, interpolate_pos_encoding=True)
        return out.last_hidden_state[:, 0]

    def _fuse_views(self, cls_per_view):
        """Fuse a list of (B*T, D) CLS tokens → (B*T, D)."""
        if len(cls_per_view) == 1:
            return cls_per_view[0]
        if self.view_emb is not None:
            cls_per_view = [c + self.view_emb[i] for i, c in enumerate(cls_per_view)]
        if self.view_fuse is not None:
            return self.view_fuse(torch.cat(cls_per_view, dim=-1))
        return torch.stack(cls_per_view, dim=0).mean(dim=0)

    def encode(self, info):
        """Encode observations and actions into embeddings.
        info: dict with one or more camera pixel keys (declared via camera_keys)
              and an optional action key.
        """

        cls_per_view = []
        b = None
        for key in self.camera_keys:
            pixels = info[key].float()
            if b is None:
                b = pixels.size(0)
            pixels = rearrange(pixels, "b t ... -> (b t) ...")
            cls_per_view.append(self._encode_pixels(pixels))

        fused = self._fuse_views(cls_per_view)  # (B*T, D)
        emb = self.projector(fused)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def predict(self, emb, act_emb):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        """
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        preds = rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
        return preds

    ####################
    ## Inference only ##
    ####################

    def rollout(self, info, action_sequence, history_size: int = 3):
        """Rollout the model given an initial info dict and action sequence.
        Each camera key in info: (B, S, T, C, H, W)
        action_sequence: (B, S, T, action_dim)
         - S is the number of action plan samples
         - T is the time horizon
        """

        for key in self.camera_keys:
            assert key in info, f"{key} not in info_dict"
        ref_key = self.camera_keys[0]
        H = info[ref_key].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        # copy and encode initial info dict
        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        emb = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1)
        _init = {k: detach_clone(v) for k, v in _init.items()}

        # flatten batch and sample dimensions for rollout
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        # rollout predictor autoregressively for n_steps
        HS = history_size
        for t in range(n_steps):
            act_emb = self.action_encoder(act)
            emb_trunc = emb[:, -HS:]  # (BS, HS, D)
            act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
            pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
            emb = torch.cat([emb, pred_emb], dim=1)  # (BS, T+1, D)

            next_act = act_future[:, t : t + 1, :]  # (BS, 1, action_dim)
            act = torch.cat([act, next_act], dim=1)  # (BS, T+1, action_dim)

        # predict the last state
        act_emb = self.action_encoder(act)  # (BS, T, A_emb)
        emb_trunc = emb[:, -HS:]  # (BS, HS, D)
        act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
        pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
        emb = torch.cat([emb, pred_emb], dim=1)

        # unflatten batch and sample dimensions
        pred_rollout = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_emb"] = pred_rollout

        return info

    def criterion(self, info_dict: dict):
        """Compute the cost between predicted embeddings and goal embeddings."""
        pred_emb = info_dict["predicted_emb"]  # (B,S, T-1, dim)
        goal_emb = info_dict["goal_emb"]  # (B, S, T, dim)

        goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)

        # return last-step cost per action candidate
        cost = F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))  # (B, S)

        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """ Compute the cost of action candidates given an info dict with goal and initial state."""

        assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        # Map goal_<cam> -> <cam> so encode() can find each camera's goal frames.
        for k in list(goal.keys()):
            if k.startswith("goal_"):
                goal[k[len("goal_"):]] = goal.pop(k)
        # Back-compat: a single-camera setup may pass `goal` as the goal pixels.
        if "goal" in goal and self.camera_keys == ("pixels",):
            goal["pixels"] = goal.pop("goal")
        else:
            goal.pop("goal", None)

        goal.pop("action", None)
        goal = self.encode(goal)

        info_dict["goal_emb"] = goal["emb"]
        info_dict = self.rollout(info_dict, action_candidates)

        cost = self.criterion(info_dict)
        
        return cost
