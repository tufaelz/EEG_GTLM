import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import load_splits, subject_metrics, summarize, window_mask

OLD_TO_NEW = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}   # 10-20 renamed sites
PREFIX = ("Resting-state EEG, eyes closed, 10 second window, 19 scalp electrodes. For each electrode and "
          "frequency band two values are given: band power relative to the window average, and the share "
          "of total power. Values are z-scores.\n")
SUFFIX = "Question: Is this recording from a person with major depression? Answer:"


# scalp adjacency
def scalp_adjacency(electrodes, sigma=0.5):
    import mne
    import build_graph_dataset as bgd
    names = mne.channels.get_builtin_montages()
    std = "colin27_1020" if "colin27_1020" in names else "standard_1020"
    pos = bgd._unit_sphere(mne.channels.make_standard_montage(std).get_positions()["ch_pos"])
    P = []
    for e in electrodes:
        e2 = e if e in pos else OLD_TO_NEW.get(e, e)
        if e2 not in pos:
            raise ValueError(f"electrode {e} not found in the {std} montage")
        P.append(pos[e2])
    P = np.array(P)
    d = np.linalg.norm(P[:, None] - P[None], axis=-1)
    return np.exp(-d ** 2 / (2 * sigma ** 2)).astype(np.float32)        # 1 on the diagonal, ~0 far away


def window_matrices(graph_dir, kind, sids, n_el, scale=True):
    """(W, E, E) coupling matrices from feature_families.npz, averaged over bands and min-max scaled per window."""
    d = np.load(Path(graph_dir) / "feature_families.npz", allow_pickle=True)
    assert (d["subject_id"] == sids).all(), "feature_families.npz and electrode_features.npz windows differ"
    v = d[kind].mean(1)                                             # (W, E*(E-1)/2)
    iu = np.triu_indices(n_el, 1)
    M = np.zeros((len(v), n_el, n_el), np.float32)
    if scale:
        lo, hi = v.min(1, keepdims=True), v.max(1, keepdims=True)
        v = (v - lo) / (hi - lo + 1e-9)
    M[:, iu[0], iu[1]] = v
    M = M + M.transpose(0, 2, 1)
    M[:, np.arange(n_el), np.arange(n_el)] = 1.0 if scale else 0.0
    return M


VG_NAMES = ["power", "relative", "vg degree", "vg density", "vg diameter", "vg entropy", "vg efficiency"]


def node_prefix(nodes, feat_names):
    return ("Resting-state EEG, eyes closed, 10 second window. Each line is one scalp region and frequency band "
            f"({len(nodes)} lines). The values on each line are z-scores of: {', '.join(feat_names)}.\n")


def vg_matrices(graph_dir, which, n_nodes):
    """(W, N, N) pairwise visibility-graph similarity from arrays.npz P, min-max scaled per window, diagonal 1."""
    d = np.load(Path(graph_dir) / "arrays.npz", allow_pickle=True)
    ch = {"js": 0, "degcorr": 1, "envcorr": 2}[which]
    M = np.nan_to_num(d["P"][..., ch].astype(np.float32))
    if which == "js":
        M = 1.0 - M                                              # divergence -> similarity
    iu = np.triu_indices(n_nodes, 1)
    v = M[:, iu[0], iu[1]]
    lo, hi = v.min(1, keepdims=True), v.max(1, keepdims=True)
    v = (v - lo) / (hi - lo + 1e-9)
    out = np.zeros_like(M)
    out[:, iu[0], iu[1]] = v
    out = out + out.transpose(0, 2, 1)
    out[:, np.arange(n_nodes), np.arange(n_nodes)] = 1.0
    return out


# text + batching
class ByteTok:                                 
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 255 + 1 for c in text]}


def fmt(v):
    return f"{np.clip(v, -4, 4):+.1f}"


def electrode_line(name, z, bands, extra=None):
    parts = [f"{b} {fmt(z[j, 0])} {fmt(z[j, 1])}" for j, b in enumerate(bands)]
    if extra is not None:
        parts.append(f"coupling {fmt(extra)}")
    return f"{name}: " + ", ".join(parts) + "\n"


def encode(tok, z_win, electrodes, bands, pre, suf, extra=None):
    """-> token ids, electrode index per token (-1 = not an electrode)"""
    ids, who = list(pre), [-1] * len(pre)
    for u, name in enumerate(electrodes):
        line = (f"{name}: " + " ".join(fmt(v) for v in z_win[u]) + "\n") if bands is None else \
            electrode_line(name, z_win[u], bands, None if extra is None else extra[u])
        t = tok(line, add_special_tokens=False)["input_ids"]
        ids += t; who += [u] * len(t)
    ids += suf; who += [-1] * len(suf)
    return ids, who


def make_batch(items, A, gamma, dtype, device):
    """items: list of (ids, who). Returns ids (B,L), 4-D additive mask (B,1,L,L), last index (B,)."""
    B, L = len(items), max(len(i) for i, _ in items)
    neg = torch.finfo(dtype).min
    ids = torch.zeros(B, L, dtype=torch.long)
    mask = torch.full((B, 1, L, L), neg, dtype=dtype)
    last = torch.zeros(B, dtype=torch.long)
    A = np.asarray(A)
    n_el = A.shape[-1]
    for b, (t, who) in enumerate(items):
        Aext = torch.zeros(n_el + 1, n_el + 1)
        Aext[:n_el, :n_el] = torch.as_tensor(A[b] if A.ndim == 3 else A)
        n = len(t)
        ids[b, :n] = torch.tensor(t)
        last[b] = n - 1
        m = torch.zeros(n, n)
        if gamma != 0:
            w = torch.tensor(who); w[w < 0] = n_el
            m = gamma * Aext[w[:, None], w[None, :]]
        causal = torch.tril(torch.ones(n, n, dtype=torch.bool))
        m = torch.where(causal, m, torch.full_like(m, neg))
        mask[b, 0, :n, :n] = m.to(dtype)
        idx = torch.arange(L)
        mask[b, 0, idx, idx] = 0                      # every position sees itself (keeps pad rows finite)
    return ids.to(device), mask.to(device), last.to(device)


def scores(backbone, head_w, ids, mask, last):
    h = backbone(input_ids=ids, attention_mask=mask).last_hidden_state
    hl = h[torch.arange(len(last), device=h.device), last]
    return hl.float() @ head_w.float().T                # (B, 2): [no, yes]


# model
def load_model(args, device):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM
    if args.debug_tiny:
        cfg = Qwen2Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                          tie_word_embeddings=True)
        model, dtype = Qwen2ForCausalLM(cfg).float(), torch.float32
    else:
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        try:
            model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    for p in model.parameters():
        p.requires_grad = False
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    peft_model = get_peft_model(model, lora)
    backbone = peft_model.base_model.model.model
    head_full = model.get_output_embeddings().weight
    return peft_model, backbone, head_full, dtype


def selftest(backbone, head_w, tok, A, A_shuf, electrodes, bands, pre, suf, dtype, device, tol, zshape):
    """Checks that (1) padding does not change a sample's scores, (2) the bias changes them,
    (3) the shuffled control differs from the real layout."""
    rng = np.random.default_rng(0)
    z = [rng.normal(size=zshape) for _ in range(2)]
    items = [encode(tok, w, electrodes, bands, pre, suf) for w in z]
    items[1] = (items[1][0][:-15], items[1][1][:-15])           # make lengths differ -> padding
    backbone.eval()
    with torch.no_grad():
        both = scores(backbone, head_w, *make_batch(items, A, 2.0, dtype, device))
        single = [scores(backbone, head_w, *make_batch([it], A, 2.0, dtype, device)) for it in items]
        pad_err = max((both[i] - single[i][0]).abs().max().item() for i in range(2))
        s0 = scores(backbone, head_w, *make_batch(items[:1], A, 0.0, dtype, device))
        s_adj = scores(backbone, head_w, *make_batch(items[:1], A, 2.0, dtype, device))
        s_shuf = scores(backbone, head_w, *make_batch(items[:1], A_shuf, 2.0, dtype, device))
        # noise floor: the same sample alone vs. duplicated in a batch (same length, NO padding)
        twin = scores(backbone, head_w, *make_batch([items[0], items[0]], A, 2.0, dtype, device))
        noise = (twin[0] - single[0][0]).abs().max().item()
    bias_eff = (s0 - s_adj).abs().max().item()
    shuf_eff = (s_adj - s_shuf).abs().max().item()
    print(f"selftest: padding error {pad_err:.2e} | numeric noise floor (no padding) {noise:.2e} | "
          f"effect of bias {bias_eff:.2e} | adjacency vs shuffled {shuf_eff:.2e} | tolerance {tol}")
    assert pad_err < tol, (f"padding error {pad_err:.3g} is above the tolerance {tol}. If it is of the same size as the "
                           f"numeric noise floor ({noise:.3g}) it is bf16 rounding: rerun with --selftest_tol {max(1.0, 2 * pad_err):.1f}. "
                           "If it is much larger than the noise floor, the 4-D mask is not applied as expected.")
    assert bias_eff > 1e-6, "the bias has no effect on the output: the 4-D mask is being ignored or overwritten"
    assert shuf_eff > 1e-6, "shuffled and real layouts give identical scores"


# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--bias", choices=["none", "adjacency", "shuffled", "coh", "icoh", "coh_shuffled", "icoh_shuffled",
                                       "vg_js", "vg_degcorr", "vg_envcorr",
                                       "vg_js_shuffled", "vg_degcorr_shuffled", "vg_envcorr_shuffled"],
                    default="adjacency")
    ap.add_argument("--unit", choices=["electrode", "node"], default="electrode",
                    help="electrode = 19 electrode lines (default); node = the 15 region x band visibility-graph nodes")
    ap.add_argument("--node_feats", choices=["power", "vg"], default="vg",
                    help="node mode: power = 2 power values per node (control), vg = power + 5 visibility-graph measures")
    ap.add_argument("--text_coupling", choices=["none", "coh", "icoh"], default="none",
                    help="ALSO write each electrode's average coupling with the other electrodes into its text line "
                         "(same information as the coh/icoh bias, but given as text). Use with --bias none to test "
                         "whether the attention bias is a better way to inject structure than plain text.")
    ap.add_argument("--gamma", type=float, default=2.0, help="strength of the attention bias")
    ap.add_argument("--sigma", type=float, default=0.5, help="width of the scalp-distance kernel")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--folds", type=int, default=0, help="use only the first N folds (0 = all 15)")
    ap.add_argument("--win_per_subject", type=int, default=0,
                    help="train on at most this many windows per subject (0 = all); test always uses all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selftest_tol", type=float, default=0.0,
                    help="max allowed |padded - unpadded| score difference in the start-up self-check "
                         "(0 = default: 1e-4 in float32, 0.25 in bf16)")
    ap.add_argument("--debug_tiny", action="store_true", help="tiny random model + byte tokenizer, CPU, for testing")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| bias:", args.bias, "| text coupling:", args.text_coupling, "| gamma:", args.gamma if args.bias != "none" else 0)

    node_mode = args.unit == "node"
    if node_mode:
        assert args.text_coupling == "none", "--text_coupling is for electrode mode"
        assert args.bias == "none" or args.bias.startswith("vg_"), "node mode takes --bias none or vg_*"
        d = np.load(Path(args.graph_dir) / "arrays.npz", allow_pickle=True)
        sids, y = d["subject_id"], d["label"].astype(int)
        electrodes = [str(n).replace("_", " ") for n in d["node_names"]]          # the text units
        nf = 2 if args.node_feats == "power" else 7
        Xn = np.nan_to_num(d["X_nodes"][..., :nf].astype(np.float32))
        Xn[..., 0] -= Xn[..., 0].reshape(len(y), -1).mean(1)[:, None]            # gain-invariant power (dB)
        X, bands = Xn, None
        zshape = (len(electrodes), nf)
        feat_names = VG_NAMES[:nf]
        print(f"{len(y)} windows, {len(set(sids))} subjects, {len(electrodes)} nodes, features {feat_names}")
        n_u = len(electrodes)
        perm = np.random.default_rng(args.seed).permutation(n_u)
        if args.bias == "none":
            A_use = np.eye(n_u, dtype=np.float32)
            A, A_shuf = vg_matrices(args.graph_dir, "js", n_u).mean(0), None
        else:
            which = args.bias[3:].split("_shuffled")[0]
            A_all = vg_matrices(args.graph_dir, which, n_u)
            A = A_all.mean(0)
            A_use = A_all[:, perm][:, :, perm] if args.bias.endswith("_shuffled") else A_all
        A_shuf = A[np.ix_(perm, perm)]
    else:
        assert not args.bias.startswith("vg_"), "vg_* biases need --unit node"
        z = np.load(Path(args.graph_dir) / "electrode_features.npz", allow_pickle=True)
        F, sids, y = z["F"], z["subject_id"], z["label"].astype(int)
        electrodes, bands = [str(e) for e in z["electrodes"]], [str(b) for b in z["bands"]]
        ab, rel = F[..., 0], F[..., 1]
        ab = ab - ab.reshape(len(y), -1).mean(1)[:, None, None]       # gain-invariant absolute power
        X = np.stack([ab, rel], axis=-1).astype(np.float32)           # (W, E, nb, 2)
        zshape = (len(electrodes), len(bands), 2)
        print(f"{len(y)} windows, {len(set(sids))} subjects, {len(electrodes)} electrodes, bands {bands}")

        A = scalp_adjacency(electrodes, args.sigma)
        perm = np.random.default_rng(args.seed).permutation(len(electrodes))
        A_shuf = A[np.ix_(perm, perm)]
        if args.bias in ("none", "adjacency", "shuffled"):
            A_use = {"none": A, "adjacency": A, "shuffled": A_shuf}[args.bias]
        else:
            kind = args.bias.split("_")[0]
            A_use = window_matrices(args.graph_dir, kind, sids, len(electrodes))
            if args.bias.endswith("_shuffled"):
                A_use = A_use[:, perm][:, :, perm]
    gamma = 0.0 if args.bias == "none" else args.gamma

    if args.debug_tiny:
        tok, id_no, id_yes = ByteTok(), ord("n") % 255 + 1, ord("y") % 255 + 1
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        id_no, id_yes = tok(" no", add_special_tokens=False)["input_ids"][0], tok(" yes", add_special_tokens=False)["input_ids"][0]
        assert id_no != id_yes
    prefix = node_prefix(electrodes, feat_names) if node_mode else \
        PREFIX + ("The last value on each line is the electrode's average coupling with the other electrodes.\n"
                  if args.text_coupling != "none" else "")
    pre = tok(prefix, add_special_tokens=False)["input_ids"]
    tag = args.bias + ("" if args.text_coupling == "none" else f"+text-{args.text_coupling}")
    if node_mode:
        tag = f"nodes-{args.node_feats}+{args.bias}"
    C_all = None
    if args.text_coupling != "none":
        R = window_matrices(args.graph_dir, args.text_coupling, sids, len(electrodes), scale=False)
        C_all = R.sum(2) / (len(electrodes) - 1)                        # (W, E) mean coupling to the others
    suf = tok(SUFFIX, add_special_tokens=False)["input_ids"]

    splits = load_splits(args.splits)["splits"]
    if args.folds:
        splits = splits[:args.folds]
    name = f"GTLM [{tag}]"
    rows, preds = [], []
    rng = np.random.default_rng(args.seed)
    for k, sp in enumerate(splits):
        t0 = time.time()
        torch.manual_seed(args.seed + k)
        tr = window_mask(sids, sp["train"] + sp["val"]); te = window_mask(sids, sp["test"])
        tr_idx = np.where(tr)[0]
        if args.win_per_subject:
            keep = []
            for s in sp["train"] + sp["val"]:
                w = tr_idx[sids[tr_idx] == s]
                keep += list(rng.choice(w, min(len(w), args.win_per_subject), replace=False))
            tr_idx = np.array(sorted(keep))
        te_idx = np.where(te)[0]
        mu = X[tr_idx].mean(0); sd = X[tr_idx].std(0) + 1e-6
        Z = (X - mu) / sd                                           # train-fold statistics only
        if C_all is not None:
            cmu, csd = C_all[tr_idx].mean(0), C_all[tr_idx].std(0) + 1e-6
            Cz = (C_all - cmu) / csd

        peft_model, backbone, head_full, dtype = load_model(args, device)
        peft_model.to(device)
        head_w = head_full[[id_no, id_yes]].detach().to(device)
        if k == 0:
            selftest(backbone, head_w, tok, A, A_shuf, electrodes, bands, pre, suf, dtype, device,
                     tol=args.selftest_tol or (1e-4 if dtype == torch.float32 else 0.25), zshape=zshape)
        params = [p for p in peft_model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        n_steps = args.epochs * int(np.ceil(len(tr_idx) / args.bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=n_steps, pct_start=0.1)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)

        step = 0
        for ep in range(args.epochs):
            backbone.train()
            order = rng.permutation(tr_idx)
            tot = 0.0
            for i in range(0, len(order), args.bs):
                b = order[i:i + args.bs]
                items = [encode(tok, Z[j], electrodes, bands, pre, suf, None if C_all is None else Cz[j]) for j in b]
                ids, mask, last = make_batch(items, A_use[b] if A_use.ndim == 3 else A_use, gamma, dtype, device)
                with amp:
                    s = scores(backbone, head_w, ids, mask, last)
                loss = torch.nn.functional.cross_entropy(s, torch.as_tensor(y[b], device=device))
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); step += 1; tot += loss.item() * len(b)
            print(f"  fold {k} epoch {ep + 1}/{args.epochs}: train loss {tot / len(order):.3f}")

        backbone.eval(); p = np.zeros(len(te_idx))
        with torch.no_grad(), amp:
            for i in range(0, len(te_idx), 16):
                b = te_idx[i:i + 16]
                items = [encode(tok, Z[j], electrodes, bands, pre, suf, None if C_all is None else Cz[j]) for j in b]
                ids, mask, last = make_batch(items, A_use[b] if A_use.ndim == 3 else A_use, gamma, dtype, device)
                p[i:i + len(b)] = torch.softmax(scores(backbone, head_w, ids, mask, last), -1)[:, 1].cpu().numpy()
        m, subj = subject_metrics(sids[te_idx], y[te_idx], p)
        rows.append({"model": name, "repeat": sp["repeat"], "fold": sp["fold"], **m})
        subj["model"], subj["repeat"], subj["fold"] = name, sp["repeat"], sp["fold"]
        preds.append(subj)
        print(f"repeat {sp['repeat']} fold {sp['fold']}: subject AUROC {m['subj_auroc']:.3f} "
              f"({len(te_idx)} test windows, {time.time() - t0:.0f}s)")
        pd.concat(preds).to_csv(out / f"gtlm_{tag}_subject_predictions.csv", index=False)
        del peft_model, backbone, opt
        if device == "cuda":
            torch.cuda.empty_cache()
    summarize(rows, out / f"gtlm_{tag}_results.csv")


if __name__ == "__main__":
    main()