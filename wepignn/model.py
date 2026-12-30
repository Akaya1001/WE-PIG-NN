"""Farm network with three physical branches: node MLP, or compact graph network with wake message passing."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import CFG
from .graph import tensors

C = CFG["network"]
INPUTS = ["x_aero", "x_pos", "x_wake", "x_fline", "x_vs", "edge_AE_norm"]


def encoder(i, d, p):
    return nn.Sequential(nn.Linear(i, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(p), nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU())


def head(i, d, o, p=None):
    return nn.Sequential(nn.Linear(i, d), nn.SiLU(), *([] if p is None else [nn.Dropout(p)]), nn.Linear(d, o))


def limited(x, limit):
    return limit * torch.tanh(x / limit)


class GATv2(nn.Module):
    """Graph attention with edge features (Brody et al., 2022); `link` holds the source and target of every edge."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.shape, self.dropout = (-1, heads, d // heads), dropout
        self.lin_l, self.lin_r, self.lin_edge = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d, bias=False)
        self.att, self.bias = nn.Parameter(torch.empty(1, *self.shape[1:])), nn.Parameter(torch.zeros(d))
        for w in (self.lin_l.weight, self.lin_l.bias, self.lin_r.weight, self.lin_r.bias, self.lin_edge.weight, self.att):
            limit = math.sqrt(6.0 / sum(w.shape[-2:])) if w.ndim > 1 else 1.0 / math.sqrt(d)
            nn.init.uniform_(w, -limit, limit)

    def forward(self, x, link, edge):
        source, target = link
        left, right = self.lin_l(x).view(self.shape), self.lin_r(x).view(self.shape)
        score = (F.leaky_relu(right[target] + left[source] + self.lin_edge(edge).view(self.shape), 0.2) * self.att).sum(-1)
        top = score.new_zeros(len(x), score.shape[1]).scatter_reduce(0, target[:, None].expand_as(score), score.detach(), "amax", include_self=False)
        share = (score - top[target]).exp()
        share = share / (share.new_zeros(top.shape).index_add(0, target, share) + 1e-16)[target]
        share = F.dropout(share, self.dropout, self.training)
        return left.new_zeros(left.shape).index_add(0, target, left[source] * share[..., None]).flatten(1) + self.bias


class FarmNet(nn.Module):
    """Corrects the predictions of the single-turbine networks for each turbine (n, 12)."""

    def __init__(self, sizes, d=32, dropout=0.18):
        super().__init__()
        self.wake_enc = nn.Sequential(nn.Linear(sizes["x_wake"], d), nn.LayerNorm(d), nn.SiLU())
        self.edge_enc = nn.Sequential(nn.Linear(sizes["edge_AE_norm"], d), nn.LayerNorm(d), nn.SiLU())
        self.wake_gate_scale = nn.Parameter(torch.tensor([3.0, 8.0, 4.0]))
        self.convs = nn.ModuleList(GATv2(d, 4, dropout) for _ in range(2))
        self.wnorms = nn.ModuleList(nn.LayerNorm(d) for _ in range(2))
        self.aero_enc, self.aero_wake_proj = encoder(sizes["x_aero"], d, dropout), nn.Linear(d, d)
        self.pow_head, self.l5_head = head(d, d, 1), head(d, d, 5)
        self.pos_enc, self.pos_wake_proj = encoder(sizes["x_pos"], d, dropout), nn.Linear(d, d)
        self.yaw_head, self.ff_gain, self.xy_head = head(d, d, 1), nn.Parameter(torch.zeros(4)), head(d + 6, d, 2, dropout)
        self.line_enc, self.line_upd = encoder(sizes["x_fline"], d, dropout), encoder(2 * d + 6, d, dropout)
        self.line_gate, self.line_delta = head(3 * d, d, 5), head(3 * d, d, 1, dropout)
        self.vs_branch = nn.Sequential(nn.Linear(3 * d + sizes["x_vs"], d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(0.12),
                                       nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        for m in (self.aero_wake_proj, self.pos_wake_proj, self.pow_head[-1], self.l5_head[-1], self.yaw_head[-1], self.xy_head[-1],
                  self.line_delta[-1], self.vs_branch[-1], self.line_gate[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.line_gate[-1].bias.data = torch.tensor([0.5, 0.5, -1.5, -3.0, -3.5])

    def forward(self, b):
        # Wake state of each turbine, updated along the wake edges
        gate = torch.tanh((b["strength"] * F.softplus(self.wake_gate_scale)).sum(-1, keepdim=True))
        first = wake = self.wake_enc(b["x_wake"])
        if b["link"].shape[1]:
            edge = self.edge_enc(b["edge_AE_norm"])
            for conv, norm in zip(self.convs, self.wnorms):
                wake = norm(wake + gate * conv(wake, b["link"], edge))
        change = gate * (wake - first)

        # Power and structural loads
        h = self.aero_enc(b["x_aero"]) + self.aero_wake_proj(change)
        power = F.softplus(b["power"][:, None] + self.pow_head(h) * 1200.0, beta=0.01)
        structure = b["structure"] * torch.exp(limited(self.l5_head(h), C["limits"]["structure"]))

        # Yaw, then surge and sway with the thrust turned by the yaw
        def drift(yaw):
            force = b["thrust"] * torch.cat([torch.cos(yaw * (math.pi / 180.0)) - 1.0, torch.sin(yaw * (math.pi / 180.0))], -1)
            return 10.0 * torch.asinh(torch.einsum("nij,nj->ni", b["compliance"], force) / 10.0)
        h = self.pos_enc(b["x_pos"]) + self.pos_wake_proj(change)
        yaw = b["yaw"][:, None] + self.yaw_head(h) * 2.5
        turn = yaw - b["pose"][:, 2:]
        relative, total = drift(turn), drift(yaw)
        xy = self.xy_head(torch.cat([h, yaw / 3.0, turn / 3.0, relative / 10.0, total / 10.0], -1)) * 2.5
        position = torch.cat([b["pose"][:, :2] + (self.ff_gain[:2] * relative + self.ff_gain[2:] * total) + xy, yaw], -1)

        # Line loads, equivariant to the order of the lines
        shift = (position - b["pose"]).detach()[:, None]
        tension = (b["jacobian"] * shift).sum(-1, keepdim=True) / 50.0
        h = self.line_enc(b["x_fline"])
        h = h + self.line_upd(torch.cat([h, wake[:, None].expand(-1, 3, -1), (shift / 5.0).expand(-1, 3, -1), tension, b["direction"]], -1))
        h = torch.cat([h, h.mean(1, keepdim=True).expand_as(h), torch.logsumexp(h, 1, keepdim=True).expand_as(h)], -1)
        anchor = (F.softmax(self.line_gate(h), -1) * b["anchors"]).sum(-1)
        main = limited(self.line_delta(h)[..., 0], C["limits"]["line"])
        slack = limited(self.vs_branch(torch.cat([h, b["x_vs"]], -1))[..., 0], C["limits"]["slack"])
        return torch.cat([power, structure, torch.exp(anchor + main + b["gate"] * slack), position], -1)


def loss(p, y, diameter, stats):
    """Squared errors in units of the target scatter, logarithmic line and structural errors, damage of the critical line."""
    w = C["loss"]
    t = torch.tensor(w["targets"], dtype=torch.float32, device=p.device)
    linear = (t * (((p - y) / stats["std"]) ** 2).mean(0)).sum() / t.sum()
    structure = ((torch.log(p[:, 1:6].clamp_min(1.0)) - torch.log(y[:, 1:6].clamp_min(1.0))) ** 2).mean()
    a, b = (torch.log(v[:, 6:9].clamp_min(w["floor"])) for v in (p, y))
    line, relative = (((a - b) / stats["log_std"]) ** 2).mean(), F.smooth_l1_loss(a, b, beta=w["huber"])
    area = torch.log10((0.5 * math.pi * (diameter / 1.8) ** 2).clamp_min(1e-6))
    dp, dy = (3.0 * (torch.log10(v[:, 6:9].clamp_min(w["floor"])) - area) for v in (p, y))
    top = 0.5 * dp.max(1).values + 0.5 * (w["softmax"] * torch.logsumexp(dp / w["softmax"], 1))
    return (linear + w["structure"] * structure + w["line"] * line + w["relative"] * relative
            + w["critical"] * ((top - dy.max(1).values) ** 2).mean())


def scatter(y):
    """Standard deviations of the targets; the three lines are pooled."""
    std, log_std = y.std(0).clamp_min(1e-4), torch.log(y[:, 6:9].clamp_min(1e-3)).std().clamp_min(1e-4)
    std[6:9] = y[:, 6:9].std().clamp_min(1e-4)
    return dict(std=std, log_std=log_std)


def fit_scalers(data):
    """Mean and standard deviation of every network input."""
    out = {}
    for k in INPUTS:
        v = data[k].reshape(-1, data[k].shape[-1])
        out[k] = (dict(mean=v.mean(0), std=v.std(0, unbiased=False).clamp_min(1e-4)) if len(v)
                  else dict(mean=torch.zeros(v.shape[1]), std=torch.ones(v.shape[1])))
    return out


def standardize(data, scalers):
    return data | {k: ((data[k] - scalers[k]["mean"]) / scalers[k]["std"]).clamp(-6.0, 6.0) for k in INPUTS}


def select(data, farms):
    """The part of the tensors that belongs to the given farms, in ascending order."""
    keep = torch.isin(data["farm"], farms)
    edge = keep[data["link"][0]]
    link = (torch.cumsum(keep, 0) - 1)[data["link"][:, edge]]
    return {k: v[edge] if k == "edge_AE_norm" else v[keep] for k, v in data.items() if k != "link"} | dict(link=link)


def train(data, y, message_passing=False, seed_offset=0, seeds=C["seeds"], epochs=C["epochs"], rate=C["learning_rate"]["mlp"], device="cpu", log=None):
    """Train one network per seed on tensors `data` and targets y (n, 12); returns the export dictionary."""
    y = torch.as_tensor(y, dtype=torch.float32)
    scalers, stats = fit_scalers(data), scatter(y)
    data = {k: v.to(device) for k, v in (standardize(data, scalers) | dict(y=y)).items()}
    stats = {k: v.to(device) for k, v in stats.items()}
    farms, states = torch.unique(data["farm"]), []
    for seed in seeds:
        torch.manual_seed(seed + seed_offset)
        order = torch.Generator(device).manual_seed(seed + seed_offset)
        net = FarmNet({k: data[k].shape[-1] for k in INPUTS}, C["width"], C["dropout"]).to(device)
        groups = {0.0: [], C["decay"]["input"]: [], C["decay"]["hidden"]: []}
        for name, p in net.named_parameters():
            groups[0.0 if p.ndim < 2 else C["decay"]["input" if name.endswith("enc.0.weight") else "hidden"]].append(p)
        opt = torch.optim.AdamW([dict(params=v, weight_decay=k) for k, v in groups.items()], lr=rate)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, 0.02 * rate)
        average, first = None, int(C["average_from"] * epochs)
        for epoch in range(1, epochs + 1):
            net.train()
            shuffled, total = farms[torch.randperm(len(farms), generator=order, device=device)], []
            for part in shuffled.split(C["batch"]):
                b = select(data, part)
                opt.zero_grad()
                value = loss(net(b), b["y"], b["diameter"], stats)
                value.backward()
                nn.utils.clip_grad_norm_(net.parameters(), C["clip"])
                opt.step()
                total.append(value.detach())
            schedule.step()
            if log:
                log(seed, epoch, float(torch.stack(total).mean()))
            if epoch >= first:                           # average of the weights over the last epochs
                now = {k: v.detach().clone() for k, v in net.state_dict().items()}
                average = now if average is None else {k: average[k] + now[k] for k in now}
        states.append({k: (v / (epochs - first + 1)).cpu() for k, v in average.items()})
    return dict(scalers=scalers, state_dicts=states, d=C["width"], dropout=C["dropout"], drop_edges=not message_passing)


class Network:
    """Mean of the exported networks; `path` is a file written with `torch.save` or an export dictionary."""

    def __init__(self, path):
        e = path if isinstance(path, dict) else torch.load(path, map_location="cpu", weights_only=True)
        self.export, self.scalers, self.message_passing, self.nets = e, e["scalers"], not e.get("drop_edges", False), []
        for state in e["state_dicts"]:
            net = FarmNet({k: len(e["scalers"][k]["mean"]) for k in INPUTS}, int(e["d"]), float(e["dropout"]))
            net.load_state_dict(state)
            self.nets.append(net.eval())

    def __call__(self, f):
        """12 targets per turbine for the features of `graph.features` or `graph.join`."""
        return self.run(tensors(f, self.message_passing))

    @torch.no_grad()
    def run(self, data):
        b = standardize(data, self.scalers)
        return np.mean([net(b).double().numpy() for net in self.nets], 0)
