"""The few model helpers LilBuddy needs: loading a causal LM, finding its parts, a cached forward, stop tokens.
(From anttiluode/SelfSteeringAI ss/model_io.py and ss/engine.py, which took them from OffsetResolvedJspaceLens.)

Residual-stream convention: h_l = the INPUT of decoder block l = the output of block l-1; h_0 = the token embeddings.
A push "at layer l" adds to h_l, i.e. to the output of block l-1.
"""
import torch

_CACHE_KW = None


def load(model_id, device="cuda", dtype="bfloat16"):
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM

    dt = getattr(torch, dtype)
    tok = AutoTokenizer.from_pretrained(model_id)
    major = int(transformers.__version__.split(".")[0])
    kw = {"dtype": dt} if major >= 5 else {"torch_dtype": dt}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def parts(model):
    """base model, decoder layers, input embedding, final norm, output head."""
    base = model.model
    return base, base.layers, model.get_input_embeddings(), base.norm, model.get_output_embeddings()


def resid_module(model, layer):
    """The module whose output is h_layer."""
    _, layers, emb, _, _ = parts(model)
    return emb if layer == 0 else layers[layer - 1]


def out_tensor(o):
    return o[0] if isinstance(o, tuple) else o


def replace_out(o, new):
    return (new,) + tuple(o[1:]) if isinstance(o, tuple) else new


def fwd(model, ids, past):
    """One cached forward; works with the old (past_key_values) and new (cache) transformers argument names."""
    global _CACHE_KW
    if _CACHE_KW is None:
        import inspect
        _CACHE_KW = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    kw = {} if past is None else {_CACHE_KW: past}
    res = model(input_ids=ids, use_cache=True, **kw)
    nxt = res.get("cache", None)
    if nxt is None:
        nxt = res.past_key_values
    return res, nxt


def stop_ids(tok):
    out = set()
    if isinstance(getattr(tok, "eos_token_id", None), int):
        out.add(tok.eos_token_id)
    for s in ("<|im_end|>", "<|endoftext|>"):
        try:
            i = tok.convert_tokens_to_ids(s)
            if isinstance(i, int) and i >= 0 and i != getattr(tok, "unk_token_id", None):
                out.add(i)
        except Exception:
            pass
    return out
