"""Live local embodied explorer. See LIVE.md."""
import argparse
import base64
import io
import json
import math
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import nn

from buddy.brain import load
from painter import Painter
from buddy.qwen import out_tensor, replace_out, resid_module


def unit(x):
    return F.normalize(x.float(), dim=-1)


A = torch.tensor([
    [0.0, 0.0],
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
    [0.7, 0.7],
    [0.7, -0.7],
])
NAMES = ["wait", "forward", "back", "right", "left", "forward right", "forward left"]
OPPOSITE = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5}


class Room:
    def __init__(self, photos):
        self.photos = photos
        n = len(photos)
        self.objects = [
            (3.4 * math.sin(i * 2 * math.pi / n), 3.4 * math.cos(i * 2 * math.pi / n), p)
            for i, p in enumerate(photos)
        ]
        self.pose = np.zeros(3)

    @staticmethod
    def step_pose(pose, a):
        x, z, y = float(pose[0]), float(pose[1]), float(pose[2])
        y += float(a[1]) * 0.24
        x += math.sin(y) * float(a[0]) * 0.28
        z += math.cos(y) * float(a[0]) * 0.28
        return np.array([x, z, y])

    def valid_pose(self, pose):
        x,z=pose[:2]
        return all((x-X)**2+(z-Z)**2 >= .85**2 for X,Z,_ in self.objects)

    def can_move(self, candidate):
        # Permit escape from legacy overlapping canvases, but never deepen overlap.
        for X,Z,_ in self.objects:
            old=(self.pose[0]-X)**2+(self.pose[1]-Z)**2
            new=(candidate[0]-X)**2+(candidate[1]-Z)**2
            if new < .85**2 and new < old-1e-9: return False
            if new < .85**2 and old >= .85**2: return False
        return True

    def spawn(self):
        for radius in np.arange(0,100,.5):
            for angle in np.linspace(0,2*math.pi,32,endpoint=False):
                pose=np.array([radius*math.sin(angle),radius*math.cos(angle),angle])
                if self.valid_pose(pose): return pose
        raise RuntimeError("No safe spawn found")

    def move(self, a):
        candidate=self.step_pose(self.pose,a)
        if self.can_move(candidate):
            self.pose=candidate

    def frame(self, pose=None):
        pose = self.pose if pose is None else pose
        im = Image.new("RGB", (224, 224), (125, 155, 175))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 112, 224, 224), fill=(115, 105, 90))
        x, z, y = pose
        c, s = math.cos(y), math.sin(y)
        visible = []
        for X, Z, p in self.objects:
            dx, dz = X - x, Z - z
            u, v = c * dx - s * dz, s * dx + c * dz
            if v > 0.25:
                visible.append((v, u, p))
        for v, u, p in sorted(visible, key=lambda t: -t[0]):
            size = min(300, int(130 / v))
            left = int(112 + 115 * u / v - size / 2)
            top = 112 - size // 2
            if left < 224 and left + size > 0:
                im.paste(p.resize((size, size)), (left, top))
        return im


class Eye:
    def __init__(self, dev):
        from transformers import AutoImageProcessor, ViTForImageClassification

        name = "facebook/deit-small-patch16-224"
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = (
            ViTForImageClassification.from_pretrained(name, attn_implementation="eager")
            .to(dev)
            .eval()
            .requires_grad_(False)
        )
        self.dev = dev
        self.layer = 9

    @torch.no_grad()
    def state(self, ims):
        x = self.proc(images=ims, return_tensors="pt").pixel_values.to(self.dev)
        h = self.model.vit.embeddings(x)
        for b in self.model.vit.encoder.layer[: self.layer]:
            h = b(h)
            h = h[0] if isinstance(h, tuple) else h
        return h

    def encode_batch(self, ims, batch_size=32):
        out = []
        for i in range(0, len(ims), batch_size):
            out.append(self.state(ims[i : i + batch_size])[:, 1:].mean(1).float())
        return torch.cat(out, dim=0)

    def encode(self, im):
        return self.encode_batch([im])[0]

    def grads(self, im, ids):
        h = self.state([im])
        delta = torch.zeros(h.shape[-1], device=self.dev, requires_grad=True)
        z = torch.cat([h[:, :1], h[:, 1:] + delta], 1)
        for b in self.model.vit.encoder.layer[self.layer :]:
            z = b(z)
            z = z[0] if isinstance(z, tuple) else z
        scores = self.model.classifier(self.model.vit.layernorm(z)[:, 0])[0, ids]
        rows = []
        for batch in scores.split(8):
            rows.append(
                torch.autograd.grad(
                    batch,
                    delta,
                    torch.eye(len(batch), device=self.dev),
                    is_grads_batched=True,
                    retain_graph=True,
                )[0]
            )
        return torch.cat(rows).detach()


class ForwardNet(nn.Module):
    """Low-rank action-conditioned visual delta predictor."""

    def __init__(self, d, n_actions, hidden=48):
        super().__init__()
        self.enc = nn.Linear(d, hidden)
        self.act = nn.Linear(n_actions, hidden, bias=False)
        self.dec = nn.Linear(hidden, d)

    def forward(self, x_norm, a_onehot):
        return self.dec(F.gelu(self.enc(x_norm) + self.act(a_onehot)))


def fit(q, v):
    q, v = unit(q), unit(v)
    q = q - q.mean(0)
    v = v - v.mean(0)
    u, s, w = torch.linalg.svd(q.T @ v, full_matrices=False)
    k = int((s > s.max() * 1e-5).sum())
    return u[:, :k] @ w[:k]


def jpg(im):
    b = io.BytesIO()
    im.save(b, format="JPEG")
    return base64.b64encode(b.getvalue()).decode()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--photos", default="photos")
    p.add_argument("--samples", type=int, default=480)
    p.add_argument("--port", type=int, default=7861)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--pack", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lookahead", choices=("exact", "learned"), default="exact")
    p.add_argument("--eye_gain", type=float, default=0.12)
    p.add_argument("--world", default="world")
    p.add_argument("--max_canvases", type=int, default=100)
    p.add_argument("--paint_cooldown", type=float, default=60)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)

    paths = [
        x for x in sorted(Path(a.photos).glob("*"))
        if x.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    ]
    if len(paths) < 4:
        raise SystemExit("Put at least four real object photos in photos/ (jpg/png).")
    photos = [Image.open(x).convert("RGB").resize((224, 224)) for x in paths]

    world = Path(a.world); world.mkdir(exist_ok=True)
    room = Room(photos)
    if (world/"positions.json").exists():
        for i,(x,z) in enumerate(json.loads((world/"positions.json").read_text())):
            saved=world/f"canvas_{i}.png"
            if saved.exists():
                item=(x,z,Image.open(saved).convert("RGB"))
                if i<len(room.objects): room.objects[i]=item
                elif i==len(room.objects): room.objects.append(item)
    eye = Eye(a.device)

    # 1. Batched motor babbling for room centering and learned forward predictor
    n_samples = max(60, a.samples)
    before_ims, after_ims, act_idx = [], [], []
    for i in range(n_samples):
        room.pose = np.array([*np.random.uniform(-2.2, 2.2, 2), np.random.uniform(-math.pi, math.pi)])
        j = random.randrange(1, len(A))
        before_ims.append(room.frame())
        room.move(A[j])
        after_ims.append(room.frame())
        act_idx.append(j)
    print(f"encoding {n_samples} babble transitions...", flush=True)
    X = eye.encode_batch(before_ims)
    W = eye.encode_batch(after_ims)
    Y = W - X
    J = torch.tensor(act_idx, device=a.device, dtype=torch.long)
    U_oh = F.one_hot(J, num_classes=len(A)).float()

    center = X.mean(0)
    scale = (X - center).square().mean().sqrt().clamp_min(1e-3)
    net = ForwardNet(X.shape[1], len(A), hidden=48).to(a.device)

    def pred_delta(x, a_onehot):
        return net((x - center) / scale, a_onehot) * scale

    cut = int(len(X) * 0.8)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.05)
    for _ in range(500):
        ix = torch.randint(cut, (min(64, cut),), device=a.device)
        loss = (pred_delta(X[ix], U_oh[ix]) - Y[ix]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        mse = float((pred_delta(X[cut:], U_oh[cut:]) - Y[cut:]).square().mean())
        zero = float(Y[cut:].square().mean())
    print(f"forward MSE {mse:.4f} (zero baseline {zero:.4f})", flush=True)

    # 2. Load Qwen + J-lens pack and fit DeiT <-> Qwen Procrustes bridge
    brain = load(a.pack, a.device, "bfloat16" if a.device == "cuda" else "float32")
    sd_lab = brain.reader.sd.clamp_min(brain.reader.sd.median())

    bad_ids = []
    for tok_str in ("<think>", "</think>", "<|im_start|>"):
        tid = brain.tok.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(brain.tok, "unk_token_id", None):
            bad_ids.append([tid])

    pairs = {}
    for i, label in eye.model.config.id2label.items():
        for w in label.lower().split(","):
            w = w.strip()
            if w.isalpha() and w in brain.reader.index and w not in pairs:
                pairs[w] = int(i)
                break
    words = list(pairs)
    ids = list(pairs.values())
    if len(words) < 20:
        raise RuntimeError("Too few anchors")

    V = torch.stack([eye.grads(im, ids) for im in photos[:8]]).mean(0)
    Q = torch.stack([brain.reader.V[brain.reader.index[w]].float() for w in words])
    ix = torch.randperm(len(words), device=a.device)
    cut = int(0.8 * len(words))
    tr, te = ix[:cut], ix[cut:]
    R = fit(Q[tr], V[tr])
    S = fit(Q[tr], V[tr[torch.randperm(len(tr), device=a.device)]])
    qm = unit(Q[tr]).mean(0)
    vm = unit(V[tr]).mean(0)

    def bridge_score(M):
        return float((unit((unit(Q[te]) - qm) @ M) * unit(unit(V[te]) - vm)).sum(1).mean())

    metrics = dict(
        lookahead=a.lookahead,
        forward_mse=round(mse, 5),
        zero_mse=round(zero, 5),
        anchors=len(words),
        heldout_real=round(bridge_score(R), 4),
        heldout_shuffled=round(bridge_score(S), 4),
    )
    print(metrics, flush=True)

    painter = Painter(brain, words, a.device)
    metrics["sdxl_alignment"] = painter.metrics
    last_paint = -1e9
    paint_count = sum(1 for _ in (world/"paint.jsonl").open(encoding="utf8")) if (world/"paint.jsonl").exists() else 0
    vote_mean = {}

    # 3. Local web server
    lock = threading.Lock()
    state = dict(
        mode="real",
        fatigue=0.8,
        paused=False,
        nudge="",
        paint_request="",
        paint_status="Ready",
        vote={},
        vote_lift={},
        distance=0.0,
        auto_paint=True,
        intention='roam',
        intention_request='',
        frame="",
        thought="",
        seeing=[],
        trail=[],
        metrics=metrics,
        step=0,
        action="wait",
        error=0.0,
        sensory_effect=0.0,
        scores=[],
        objects=[[x, z] for x, z, _ in room.objects],
    )
    page = Path(__file__).with_name("live.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                data, typ = page, "text/html"
            elif self.path == "/state":
                with lock:
                    data = json.dumps(state).encode()
                typ = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", typ)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path != "/control":
                self.send_error(404)
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 4096:
                    raise ValueError()
                d = json.loads(self.rfile.read(n))
                with lock:
                    if d.get("mode") in ("real", "shuffled", "blind", "zero"):
                        state["mode"] = d["mode"]
                    if "fatigue" in d:
                        state["fatigue"] = max(0.0, min(2.0, float(d["fatigue"])))
                    if "paused" in d:
                        state["paused"] = bool(d["paused"])
                    if d.get("paint") in ("paint", "repaint"):
                        state["paint_request"] = d["paint"]
                    if d.get("intention") in ("stay","roam"):
                        state["intention_request"]=d["intention"]
                    if "auto_paint" in d:
                        state["auto_paint"] = bool(d["auto_paint"])
                    if "nudge" in d:
                        state["nudge"] = str(d["nudge"]).strip()[:300]
                self.send_response(204)
                self.end_headers()
            except Exception:
                self.send_error(400)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("Open http://127.0.0.1:" + str(a.port), flush=True)

    # 4. Two-speed embodied loop
    room.pose = room.spawn()
    intention = 'roam'
    fatigue = torch.zeros_like(center)
    goal = torch.zeros_like(center)
    previous_mode = None
    previous_nudge = ""
    last_think = 0.0
    expected = None
    last_action = 0
    trail = [room.pose.tolist()]
    history = []
    all_actions_oh = torch.eye(len(A), device=a.device)

    def decode_delta_words(delta_vec, k=6):
        if delta_vec.norm().item() < 1e-6:
            return []
        z = brain.reader.raw(delta_vec[None].to(brain.reader.V.device))[0] / sd_lab
        return [brain.reader.words[int(i)] for i in torch.topk(z, k)[1]]

    def think(v, M, blind, nudge):
        opener = "I am drifting through an open space, letting whatever catches my eye shape my next thought:"
        tail = " ".join(history[-2:])
        prompt = opener + (" " + tail if tail else "")
        nudge_prefix_len = len(brain.tok.encode(prompt, add_special_tokens=False))
        if nudge:
            prompt = prompt + " " + nudge
        ids_t = brain.tok(prompt, return_tensors="pt").input_ids.to(a.device)

        push = unit((v - center) @ M.T @ brain.R) * float(brain.hbar) * a.eye_gain
        if blind:
            push.zero_()

        def hook(m, args, o):
            h = out_tensor(o).clone()
            h = h + push.to(h.dtype)
            return replace_out(o, h)

        with torch.no_grad():
            base_h = brain.model.model(
                input_ids=ids_t, output_hidden_states=True, use_cache=False
            ).hidden_states[brain.l_read][0].float()

            handle = resid_module(brain.model, brain.l_steer).register_forward_hook(hook)
            try:
                steered_h = brain.model.model(
                    input_ids=ids_t, output_hidden_states=True, use_cache=False
                ).hidden_states[brain.l_read][0].float()
                gen_kw = dict(
                    max_new_tokens=32,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.9,
                    repetition_penalty=1.15,
                    pad_token_id=brain.tok.eos_token_id,
                    use_cache=False,
                    attention_mask=torch.ones_like(ids_t),
                )
                if bad_ids:
                    gen_kw["bad_words_ids"] = bad_ids
                out_ids = brain.model.generate(ids_t, **gen_kw)
            finally:
                handle.remove()

            # Read outgoing goal from nudge tokens (if nudged) or new thought tokens
            new_toks = out_ids[0, ids_t.shape[1] :]
            thought = brain.tok.decode(new_toks, skip_special_tokens=True).strip()
            if nudge and ids_t.shape[1] > nudge_prefix_len:
                gist = steered_h[nudge_prefix_len:].mean(0) - brain.mu
            elif len(new_toks) > 0:
                full_h = brain.model.model(
                    input_ids=out_ids, output_hidden_states=True, use_cache=False
                ).hidden_states[brain.l_read][0].float()
                gist = full_h[ids_t.shape[1] :].mean(0) - brain.mu
            else:
                gist = steered_h.mean(0) - brain.mu

        delta_h = (steered_h - base_h).mean(0)
        effect = float(delta_h.norm())
        seeing = [] if blind else decode_delta_words(delta_h, k=6)
        g = (unit(gist) - qm) @ M
        return unit(g), thought, seeing, effect, gist

    @torch.no_grad()
    def vote_action(thought, intention):
        prompt = ("I am drifting through an open landscape. My latest thought: " + thought +
                  f"\nMy current intention is {intention}. I can stay here, roam elsewhere, paint a new picture, or repaint the picture in front of me. "
                  "I choose one action: ")
        scores = []
        for option in ("stay", "roam", "paint", "repaint"):
            prefix = brain.tok.encode(prompt.rstrip(), add_special_tokens=False)
            ids = brain.tok.encode(prompt.rstrip()+" "+option, add_special_tokens=False)
            # Score continuation tokens, including any boundary retokenization.
            k = 0
            while k < min(len(prefix),len(ids)) and prefix[k]==ids[k]:
                k += 1
            t = torch.tensor([ids],device=a.device)
            logits = brain.model(input_ids=t,use_cache=False).logits[0].float()
            lp = logits[k-1:-1].log_softmax(-1)
            scores.append(float(lp.gather(1,t[0,k:,None]).mean()))
        probs = torch.tensor(scores).softmax(0).tolist()
        return dict(zip(("stay","roam","paint","repaint"),probs))

    try:
        while True:
            with lock:
                mode = state["mode"]
                paused = state["paused"]
                strength = state["fatigue"]
                nudge = state["nudge"]
                request = state["paint_request"]
                auto_paint = state["auto_paint"]
                intent_request = state["intention_request"]
                if not paused: state["intention_request"]=""
                if not paused: state["paint_request"] = ""
            if paused:
                time.sleep(0.15)
                continue

            if intent_request: intention=intent_request
            im = room.frame()
            v = eye.encode(im)
            error = 0.0 if expected is None else float((v - expected).norm())

            if mode != previous_mode:
                goal.zero_()
                fatigue.zero_()
                last_think = 0.0
                last_action = 0
                previous_mode = mode
                vote_mean.clear()

            if nudge != previous_nudge:
                last_think = 0.0
                previous_nudge = nudge

            if request or time.monotonic() - last_think > 4.0:
                M = S if mode == "shuffled" else R
                goal, thought, seeing, effect, gist = think(v, M, mode in ("blind", "zero"), nudge)
                command = ""
                ready = time.monotonic()-last_paint >= a.paint_cooldown
                vote = vote_action(thought, intention) if mode != "zero" else {}
                lift = {k: (math.log(max(v,1e-6)/max(1-v,1e-6))-math.log(max(vote_mean.get(k,v),1e-6)/max(1-vote_mean.get(k,v),1e-6))) for k,v in vote.items()}
                for k,vote_p in vote.items():
                    vote_mean[k] = .95*vote_mean.get(k,vote_p)+.05*vote_p
                if request:
                    command = "/"+request
                elif vote and not intent_request:
                    winner = max(lift,key=lift.get)
                    if lift[winner] > .35:
                        if winner in ("stay","roam"):
                            intention=winner
                        elif auto_paint and ready:
                            command="/"+winner
                with lock:
                    state["vote"] = vote
                    state["vote_lift"] = lift
                    if command:
                        state["paint_status"] = ("Zero mode: painting disabled" if mode=="zero" else
                            "Cooldown" if not ready else "Selecting canvas")
                if command and mode != "zero" and (ready or request):
                    x,z,y=room.pose
                    visible=[]
                    for i,(X,Z,_) in enumerate(room.objects):
                        dx,dz=X-x,Z-z
                        u,depth=math.cos(y)*dx-math.sin(y)*dz,math.sin(y)*dx+math.cos(y)*dz
                        if depth>.25 and abs(u/depth)<.8: visible.append((abs(u/depth),i))
                    idx=min(visible)[1] if visible else None
                    if command=="/paint":
                        idx=len(room.objects) if len(room.objects)<len(photos)+a.max_canvases else None
                    if command=="/paint" and idx is not None:
                        placement=None
                        for distance in (2.,3.,4.,5.):
                            X,Z=x+distance*math.sin(y),z+distance*math.cos(y)
                            if all((X-P)**2+(Z-Q)**2>=1.7**2 for P,Q,_ in room.objects):
                                placement=(X,Z)
                                break
                        if placement is None: idx=None
                    if idx is None:
                        with lock: state["paint_status"]="No available canvas"
                    if idx is not None:
                        last_paint=time.monotonic()
                        try:
                            with lock: state["paint_status"]="Painting..."
                            print("Painting",command,idx,flush=True)
                            picture=painter.paint(gist,mode=="shuffled",a.seed+paint_count)
                            paint_count+=1
                            picture.save(world / f"canvas_{idx}.png")
                            if idx==len(room.objects):
                                X,Z=placement
                                room.objects.append((X,Z,picture))
                            else:
                                X,Z,_=room.objects[idx]; room.objects[idx]=(X,Z,picture)
                            (world/"positions.json").write_text(json.dumps([[X,Z] for X,Z,_ in room.objects]))
                            with lock:
                                state["objects"]=[[X,Z] for X,Z,_ in room.objects]
                                state["paint_status"]=f"Painted canvas {idx}"
                                state["painting"]=jpg(picture)
                            with open(world/"paint.jsonl","a") as f: f.write(json.dumps(dict(command=command,canvas=idx,mode=mode,source="manual" if request else "auto",vote=vote,seed=a.seed+paint_count-1))+"\n")
                            expected=None
                            im=room.frame()
                            v=eye.encode(im)
                        except Exception as exc:
                            print("Paint failed:",exc,flush=True)
                            with lock: state["paint_status"]="Paint failed: "+str(exc)
                if thought:
                    history.append(thought)
                    history = history[-3:]
                if mode == "zero":
                    goal.zero_()
                with lock:
                    state.update(
                        thought=thought,
                        seeing=seeing,
                        sensory_effect=effect,
                        thought_frame=jpg(im),
                    )
                last_think = time.monotonic()

            with torch.no_grad():
                pred_deltas = pred_delta(v.expand(len(A), -1), all_actions_oh)
                pred_deltas[0].zero_()

                if a.lookahead == "exact":
                    cand_ims = [im] + [room.frame(room.step_pose(room.pose, A[k])) for k in range(1, len(A))]
                    next_views = eye.encode_batch(cand_ims)
                else:
                    next_views = v.unsqueeze(0) + pred_deltas

                fatigue = 0.90 * fatigue + 0.10 * unit(v - center)
                if mode == "zero":
                    scores = torch.zeros(len(A), device=a.device)
                else:
                    target = goal - strength * fatigue
                    scores = unit(next_views - center) @ target
                    if last_action in OPPOSITE:
                        scores[OPPOSITE[last_action]] -= 0.015
                for k in range(1,len(A)):
                    candidate=room.step_pose(room.pose,A[k])
                    if not room.can_move(candidate):
                        scores[k]=-1e9
                if mode != "zero":
                    if intention=="stay":
                        for k in (1,2,5,6): scores[k]=-1e9
                        scores[0]+=.025
                    else:
                        for k in (1,5,6):
                            if scores[k]>-1e8: scores[k]+=.06
                        scores[0]-=.03
                j = int(scores.argmax())
                valid_moves=[k for k in (1,5,6,2,3,4) if float(scores[k])>-1e8]
                spread=max((float((next_views[k]-next_views[0]).norm()) for k in valid_moves),default=0.)
                if mode!="zero" and intention=="roam" and valid_moves and spread<1e-3:
                    forward=[k for k in (1,5,6) if k in valid_moves]
                    choices=forward or valid_moves
                    j=1 if 1 in choices and random.random()<.85 else random.choice(choices)
                expected = v + pred_deltas[j]

            prev_pose = room.pose.copy()
            room.move(A[j])
            last_action = j
            if np.linalg.norm(room.pose[:2] - prev_pose[:2]) > 1e-4 or abs(room.pose[2] - prev_pose[2]) > 1e-4:
                trail.append(room.pose.tolist())
                trail = trail[-600:]

            with lock:
                state.update(
                    frame=jpg(room.frame()),
                    trail=trail,
                    action=NAMES[j],
                    intention=intention,
                    distance=float(np.linalg.norm(room.pose[:2])),
                    error=error,
                    scores=[round(float(x), 4) for x in scores.tolist()],
                    step=state["step"] + 1,
                )
                record = {
                    k: state[k]
                    for k in ("mode", "step", "action", "intention", "vote", "vote_lift", "error", "scores", "sensory_effect", "thought", "seeing")
                }
                record["pose"] = room.pose.tolist()

            with open("live_log.jsonl", "a", encoding="utf8") as f:
                f.write(json.dumps(record) + "\n")
            time.sleep(0.18)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
