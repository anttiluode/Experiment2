"""A LilBuddy pack: the few measured pieces LilBuddy reads, in one file (about 130 MB for Qwen3-1.7B). The one for
Qwen3-1.7B is at huggingface.co/Aluode/LilBuddyLenses and is downloaded on first run.

What is in it (for the read layer only):
    ids, words      the readout word list (clean words)
    V               their J-lens word directions at the read layer (N, d), fp16
    mu, sd          the readout baseline (topic-balanced) per word
    mu_read         the mean read-layer state over the baseline (a gist is a mean state minus this)
    hbar            mean |h| at the push layer
    R               the rotation from the read layer to the push layer's later-perp channel
    l_read, l_steer, model
The model's own weights are not in it: they come from the Hugging Face hub as usual. Packs are made with
export_pack.py in anttiluode/LilBuddy, which needs the full lens (OffsetResolvedJspaceLens) and SelfSteeringAI.
"""
import torch

VERSION = 1


def export(brain, model_id, path):
    r = brain.reader
    torch.save({"version": VERSION, "model": model_id, "ids": list(r.ids), "words": list(r.words),
                "V": r.V.half().cpu(), "mu": r.mu.float().cpu(), "sd": r.sd.float().cpu(),
                "mu_read": brain.mu.float().cpu(), "hbar": float(brain.hbar), "R": brain.R.float().cpu(),
                "l_read": int(brain.l_read), "l_steer": int(brain.l_steer)}, path)


class PackReader:
    """The z-scored J-lens readout, from a pack (same interface LilBuddy uses from SelfSteeringAI's Reader)."""

    def __init__(self, p, device):
        self.ids, self.words = list(p["ids"]), list(p["words"])
        self.V = p["V"].to(device)
        self.mu, self.sd = p["mu"].to(device), p["sd"].to(device)
        self.index = {w.lower(): i for i, w in enumerate(self.words)}

    def raw(self, h):
        return h.float() @ self.V.float().T

    def z(self, h):
        return (self.raw(h.to(self.V.device)) - self.mu) / self.sd

    def frame(self, H, K=12):
        zm = self.z(H).mean(0)
        v, i = torch.topk(zm, K)
        w = v.clamp_min(1e-3)
        w = w / w.sum()
        return [int(x) for x in i], [float(x) for x in w], [self.words[int(x)] for x in i], float((w * v).sum())


def read(path):
    p = torch.load(path, map_location="cpu")
    if p.get("version") != VERSION:
        raise ValueError(f"{path}: not a LilBuddy pack (version {p.get('version')})")
    return p
