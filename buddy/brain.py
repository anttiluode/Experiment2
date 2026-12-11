"""Loading LilBuddy's brain: the model from the Hugging Face hub, and its pack (the measured pieces it reads).

The pack (buddy/pack.py) holds, for the read layer only: the J-lens word directions of 27k readout words, their
topic-balanced baseline, the mean read-layer state, mean |h| at the push layer, and the rotation from the read layer
to the push layer's later-perp channel. It is downloaded once from huggingface.co/Aluode/LilBuddyLenses.

What each piece was measured to do (in anttiluode/SelfSteeringAI, OffsetResolvedJspaceLens and InnerSpeech2):
    J-lens readout at layer 15 (z-scored)   what the model is thinking about, as words
    gist = mean layer-15 state - baseline   the frame of a stretch of text
    rotation R, layer 15 -> layer 9 later-perp   carries a gist down into the "later" channel (held-out cos 0.27 -> 0.90)
    push unit(D R) at layer 9               keeps a thread through an interruption (68-88% vs 20%)
    a silent look-ahead                     sees a drift coming (48 tokens predicted the 100-token outcome 95%)
"""
import os

from .pack import read, PackReader
from .qwen import load as load_model, stop_ids

PACK_REPO, PACK_FILE = "Aluode/LilBuddyLenses", "Qwen3-1.7B.pack.pt"


class Brain:
    """model, tokenizer, the J-lens reader, the rotation, and where to read and push."""

    def __init__(self, model, tok, reader, R, l_read, l_steer, hbar, mu, stops, say):
        self.model, self.tok, self.reader, self.R = model, tok, reader, R
        self.l_read, self.l_steer, self.hbar, self.mu = l_read, l_steer, hbar, mu
        self.dev = next(model.parameters()).device
        self.stops = stops
        self.say = say


def pack_path(path=""):
    """A local pack if given, else the one on the hub (downloaded once into the Hugging Face cache)."""
    if path:
        return path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(PACK_REPO, PACK_FILE)


def from_pack(p, model, tok, say=print):
    dev = next(model.parameters()).device
    reader = PackReader(p, dev)
    say(f"  read layer {p['l_read']}, push layer {p['l_steer']}, {len(reader.ids)} readout words")
    return Brain(model, tok, reader, p["R"].float().to(dev), p["l_read"], p["l_steer"], p["hbar"],
                 p["mu_read"].to(dev), stop_ids(tok), say)


def load(pack="", device="cpu", dtype="float32", say=print):
    path = pack_path(pack)
    p = read(path)
    say(f"pack: {path}")
    say(f"loading {p['model']} ({device}, {dtype}) ...")
    model, tok = load_model(p["model"], device, dtype)
    return from_pack(p, model, tok, say)
