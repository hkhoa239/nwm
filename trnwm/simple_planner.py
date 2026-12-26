"""v19 simple planner (proposal/simple_planner_v19.md): the prior proposes its K most probable paths, the world model
scores each end pose against the goal image, the best-scoring path is the plan. One setting: K."""
import torch

from . import geometry as G

from .goal import expert2_scores
from .planner import path_yaw_end


@torch.no_grad()
def simple_plan(prior, residual, ctx, K, two_way=False):
    logits, mu, _ = prior(*ctx["prior_in"])                              # mu (B, 64, 8, 2) metric paths
    top = logits.topk(K, dim=1).indices                                   # K most probable components
    xy = torch.gather(mu, 1, top[..., None, None].expand(-1, -1, *mu.shape[2:]))
    yaw = path_yaw_end(xy)
    ends = torch.cat([xy[:, :, -1], yaw[..., None]], -1)
    s = expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], ends, residual)
    if two_way:
        # v20 two-way check (proposal/twoway_v20.md): also render the GOAL view moved back to the current pose
        # (the current pose seen from the candidate end is the inverse motion) and compare it with the current view.
        back = G.se2_inverse(ends.reshape(-1, 3)).view_as(ends)
        s_back = expert2_scores(ctx["feat_g"], ctx["depth_g"], ctx["cal_g"], ctx["feat_c"], ctx["cal_c"], back, residual)
        s = 0.5 * (s + s_back)
    best = s.argmax(1)
    b = torch.arange(xy.shape[0], device=xy.device)
    return xy[b, best], yaw[b, best]


def _score_pick(residual, ctx, xy, valid=None):
    yaw = path_yaw_end(xy)
    ends = torch.cat([xy[:, :, -1], yaw[..., None]], -1)
    s = expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], ends, residual)
    if valid is not None:
        s = s.masked_fill(~valid, -float("inf"))
    best = s.argmax(1); b = torch.arange(xy.shape[0], device=xy.device)
    return xy[b, best], yaw[b, best]


def _ranked_paths(prior, ctx, K):
    logits, mu, _ = prior(*ctx["prior_in"])
    top = logits.topk(K, dim=1).indices
    return torch.gather(mu, 1, top[..., None, None].expand(-1, -1, *mu.shape[2:]))


@torch.no_grad()
def p2_band(prior, residual, ctx, k, pool=64):
    """v22 P2a (proposal/p2_v22.md): the prior's `pool` paths, kept only if their end distance lies inside the range of
    end distances of the prior's top-k paths; the world model picks among the kept paths."""
    xy = _ranked_paths(prior, ctx, pool)
    r = xy[:, :, -1].norm(dim=-1)
    lo, hi = r[:, :k].min(1, keepdim=True).values, r[:, :k].max(1, keepdim=True).values
    return _score_pick(residual, ctx, xy, (r >= lo) & (r <= hi))


ANGLES_DEG = tuple(range(-30, 31, 5))


@torch.no_grad()
def p2_rotate(prior, residual, ctx, k):
    """v22 P2b (proposal/p2_v22.md): the prior's top-k paths, each rotated about the robot by 13 fixed angles (distance
    and shape kept, heading changed); the world model picks among the k*13 candidates."""
    xy = _ranked_paths(prior, ctx, k)                                         # (B,k,8,2)
    a = torch.deg2rad(torch.tensor(ANGLES_DEG, dtype=xy.dtype, device=xy.device))
    c, s = a.cos(), a.sin()
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)   # (A,2,2)
    rot = torch.einsum("aij,bktj->bkati", R, xy).reshape(xy.shape[0], -1, *xy.shape[2:])
    return _score_pick(residual, ctx, rot)


@torch.no_grad()
def mean_plan(prior, residual, ctx, K, beta):
    """v25 (proposal/prior_v25.md): the prior's K most probable paths, averaged with weights softmax(beta * world-model score).
    Choosing the single best-scoring path follows the noise in the scores; the average is the lower-error estimate."""
    xy = _ranked_paths(prior, ctx, K)
    ends = torch.cat([xy[:, :, -1], path_yaw_end(xy)[..., None]], -1)
    s = expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], ends, residual)
    m = (torch.softmax(beta * s.float(), 1)[..., None, None] * xy.float()).sum(1)
    return m, path_yaw_end(m[:, None])[:, 0]


BETA = 20.0                                                                    # 1 / tau of W3's pose-ranking loss (tau = 0.05): not tuned


@torch.no_grad()
def bayes_plan(prior, residual, ctx, beta=BETA, chunk=16):
    """v25 amendment 2: weight of path m  proportional to  prior probability * exp(beta * world-model score), over all components;
    the plan is the weighted mean path. The ranking loss softplus((s_neg - s_pos)/tau) makes exp(s/tau) a relative (pairwise) likelihood."""
    logits, mu, _ = prior(*ctx["prior_in"]); mu = mu.float()
    ends = torch.cat([mu[:, :, -1], path_yaw_end(mu)[..., None]], -1)
    s = torch.cat([expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], ends[:, i:i + chunk], residual)
                   for i in range(0, ends.shape[1], chunk)], 1)
    w = torch.softmax(torch.log_softmax(logits.float(), 1) + beta * s.float(), 1)
    m = (w[..., None, None] * mu).sum(1)
    return m, path_yaw_end(m[:, None])[:, 0]
