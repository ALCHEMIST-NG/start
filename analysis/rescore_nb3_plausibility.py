"""Re-score NB3 rationale plausibility on BANHADEX at the word level.

Why: NB3 ranks BanglaBERT WordPiece tokens, strips "##" and compares each *piece* with
whole Bengali words taken from the human explanation. A piece such as "##দের" can never
equal a word, so multi-piece words are counted as misses and precision/recall are biased
down by an amount that depends on how a model spreads attribution across pieces.

What this script does, for the two seed-42 checkpoints NB3 saved
(ml_unconstrained_seed42.pt, ml_entropy_gated_semantic_seed42.pt):

  1. Recomputes the attributions exactly as NB3 did: final-layer attention received
     (mean over heads and valid query tokens) and |grad x input| of the hateful logit,
     on the first 500 hateful test comments with an explanation longer than 10 characters.
  2. `nb3_original`: re-implements NB3's metric unchanged. This must reproduce
     results/v2/nb3/results_nb3/banhadex_plausibility_nb3.json (up to CPU-vs-GPU float
     differences), which validates the pipeline.
  3. Corrected word-level metrics: WordPiece pieces are merged into words
     (a piece starting with "##" continues the previous word); a word's score is the max
     (`word_max`, primary) or sum (`word_sum`) of its pieces; the top 20% of candidate
     content words are compared with the gold words. `token_to_word` keeps NB3's top-20%
     token selection but maps each selected piece to its full word.
  4. `random`: expected P/R/F1 of choosing the same number of candidate words at random
     (200 draws per comment), the floor any attributor has to beat.
  5. `gold_coverage`: share of gold words that exist as a merged word at all (upper bound on recall).

Gold words (as in NB3): Bengali words (length > 1, not a stop word) that occur both in
the human explanation and in the comment.

Needs: torch, transformers, numpy, pandas; the BanglaBERT tokenizer and config
(`csebuetnlp/banglabert` from the Hugging Face Hub, or a local copy via --encoder).
The encoder weights come from the checkpoints, so no model download is needed.

Usage:
    python analysis/rescore_nb3_plausibility.py --ckpt_dir <dir with ml_*_seed42.pt> \
        --data_dir <banglahateml-v2-data> [--encoder csebuetnlp/banglabert] [--out paper/v2_draft/stats]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
CAT_LABELS = ["personal offence", "abusive/violence", "political", "gender", "religious", "origin", "body shaming"]
TGT_LABELS = ["male", "female", "group", "organization", "country", "religious", "politics"]
BN_STOP = {"এই", "ও", "এবং", "করে", "করা", "হয়", "হয়েছে", "একটি", "থেকে", "নিয়ে", "বলা", "মন্তব্যটিতে", "মন্তব্য", "বক্তব্য",
           "বিরুদ্ধে", "ব্যবহার", "হিসেবে", "যে", "যা", "তার", "তাদের", "এখানে"}  # copied from NB3
BN_WORD = re.compile(r"[\u0980-\u09FF]+")


def tokenize_bn_words(text: str) -> set[str]:
    return set(w for w in BN_WORD.findall(str(text)) if len(w) > 1 and w not in BN_STOP)


def is_content_word(w: str) -> bool:
    return bool(BN_WORD.fullmatch(w)) and len(w) > 1 and w not in BN_STOP


def parse_banhadex(path: Path) -> pd.DataFrame:
    """Same parsing as NB3 (comment, hateful flag, explanation)."""
    raw = json.load(open(path, encoding="utf-8"))
    rec = []
    for item in raw:
        prompt = item["conversations"][0]["value"]
        ans = item["conversations"][1]["value"]
        m_cmt = re.search(r'Comment:\s*\n"(.*)"\s*$', prompt, flags=re.DOTALL)
        m_h = re.search(r"Hateful/Not Hateful:\s*(.+)", ans)
        rec.append({
            "comment": m_cmt.group(1) if m_cmt else prompt,
            "is_hate": int((m_h.group(1).strip() if m_h else "Not Hateful") == "Hateful"),
            "explanation": ans[:m_h.start()].strip() if m_h else "",
        })
    return pd.DataFrame(rec)


class MultiSampleHeadML(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.act = nn.ReLU()
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(5)])
        self.out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        h = self.act(self.proj(x))
        return torch.mean(torch.stack([self.out(dp(h)) for dp in self.dropouts], dim=0), dim=0)


class MultiLabelConsistencyMTL(nn.Module):
    """NB3 architecture; the encoder is built from the config and filled from the checkpoint."""

    def __init__(self, encoder_name):
        super().__init__()
        cfg = AutoConfig.from_pretrained(encoder_name)
        self.encoder = AutoModel.from_config(cfg, attn_implementation="eager")
        d = cfg.hidden_size
        self.hate_head = MultiSampleHeadML(d, 1)
        self.cat_head = MultiSampleHeadML(d, len(CAT_LABELS))
        self.tgt_head = MultiSampleHeadML(d, len(TGT_LABELS))

    def encode(self, ids, mask, output_attentions=False):
        out = self.encoder(input_ids=ids, attention_mask=mask, output_attentions=output_attentions)
        mf = mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mf).sum(1) / mf.sum(1).clamp(min=1e-9)
        return (pooled, out.attentions) if output_attentions else pooled


def attributions(m, ids, mask):
    """Exactly NB3's two attributors."""
    with torch.no_grad():
        _, attns = m.encode(ids, mask, output_attentions=True)
        last = attns[-1].mean(1)
        vq = mask.unsqueeze(-1).float()
        att = (last * vq).sum(1) / vq.sum(1).clamp(min=1e-9)
    emb = m.encoder.get_input_embeddings()
    e = emb(ids).detach().requires_grad_(True)
    out = m.encoder(inputs_embeds=e, attention_mask=mask)
    mf = mask.unsqueeze(-1).float()
    pooled = (out.last_hidden_state * mf).sum(1) / mf.sum(1).clamp(min=1e-9)
    zh = m.hate_head(pooled).squeeze(-1).sum()
    m.zero_grad(set_to_none=True)
    zh.backward()
    gxi = (e.grad * e).abs().sum(-1).detach()
    return att, gxi


def prf(pred: set, gold: set):
    inter = len(pred & gold)
    p = inter / max(len(pred), 1)
    r = inter / len(gold)
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def merge_words(toks):
    """WordPiece pieces -> list of (word, [piece positions])."""
    words = []
    for i, t in enumerate(toks):
        if t.startswith("##") and words:
            words[-1][0] += t[2:]
            words[-1][1].append(i)
        else:
            words.append([t, [i]])
    return [(w, pos) for w, pos in words]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", type=Path, required=True)
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--encoder", default="csebuetnlp/banglabert")
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "v2_draft" / "stats")
    ap.add_argument("--n_random", type=int, default=200)
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    tok = AutoTokenizer.from_pretrained(args.encoder)
    test = parse_banhadex(args.data_dir / "BANHADEX" / "llamafactory_data" / "test.json")
    sub = test[(test.is_hate == 1) & (test.explanation.str.len() > 10)].head(500).reset_index(drop=True)
    enc = tok(sub.comment.fillna("").tolist(), max_length=256, padding="max_length", truncation=True, return_tensors="pt")

    ref = json.load(open(ROOT / "results" / "v2" / "nb3" / "results_nb3" / "banhadex_plausibility_nb3.json"))
    results, per_item = {}, []
    for name in ["ml_unconstrained", "ml_entropy_gated_semantic"]:
        m = MultiLabelConsistencyMTL(args.encoder)
        state = torch.load(args.ckpt_dir / f"{name}_seed42.pt", map_location="cpu")["state_dict"]
        missing, unexpected = m.load_state_dict(state, strict=False)
        assert not unexpected and all("position_ids" in k for k in missing), (missing, unexpected)
        m.eval()
        scores = {}
        for st in range(0, len(sub), 16):
            ids, mask = enc["input_ids"][st:st + 16], enc["attention_mask"][st:st + 16]
            att, gxi = attributions(m, ids, mask)
            for i in range(ids.size(0)):
                gi = st + i
                gold = tokenize_bn_words(sub.explanation[gi]) & tokenize_bn_words(sub.comment[gi])
                if not gold:
                    continue
                valid = (mask[i] == 1).nonzero(as_tuple=True)[0]
                inner = valid[1:-1] if len(valid) > 2 else valid
                toks = tok.convert_ids_to_tokens(ids[i, inner].tolist())
                words = merge_words(toks)
                cand = [(w, pos) for w, pos in words if is_content_word(w)]
                cand_set = {w for w, _ in cand}
                for attr, vec in [("attention", att[i, inner]), ("grad_x_input", gxi[i, inner])]:
                    v = vec.float().numpy()
                    row = {"model": name, "attributor": attr, "item": gi, "n_gold": len(gold), "n_tokens": len(inner),
                           "n_cand_words": len(cand), "gold_coverage": len(gold & cand_set) / len(gold)}
                    # (A) NB3's original metric
                    top_n = max(1, int(math.ceil(0.20 * len(inner))))
                    top_pos = torch.argsort(vec, descending=True)[:top_n].tolist()
                    pred = {toks[p].replace("##", "") for p in top_pos}
                    pred = {w for w in pred if len(w) > 1 and w not in BN_STOP}
                    row["nb3_original"] = prf(pred, gold)
                    # (B) NB3's token selection, each piece mapped to its full word
                    pos2word = {p: w for w, pos in words for p in pos}
                    pred = {pos2word[p] for p in top_pos if is_content_word(pos2word[p])}
                    row["token_to_word"] = prf(pred, gold)
                    # (C) word ranking, max / sum over pieces
                    if cand:
                        k = max(1, int(math.ceil(0.20 * len(cand))))
                        for agg, f in [("word_max", np.max), ("word_sum", np.sum)]:
                            sc = np.array([f(v[pos]) for _, pos in cand])
                            order = np.argsort(-sc, kind="stable")[:k]
                            row[agg] = prf({cand[j][0] for j in order}, gold)
                        draws = [prf({cand[j][0] for j in rng.choice(len(cand), size=k, replace=False)}, gold) for _ in range(args.n_random)]
                        row["random"] = tuple(np.mean(draws, axis=0))
                    else:
                        for key in ["word_max", "word_sum", "random"]:
                            row[key] = (0.0, 0.0, 0.0)
                    per_item.append(row)
            print(f"{name}: {min(st + 16, len(sub))}/{len(sub)}", flush=True)
        del m

    df = pd.DataFrame(per_item)
    for key in ["nb3_original", "token_to_word", "word_max", "word_sum", "random"]:
        df[[f"{key}_p", f"{key}_r", f"{key}_f1"]] = pd.DataFrame(df[key].tolist(), index=df.index)
        df = df.drop(columns=key)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "banhadex_plausibility_items.csv", index=False)

    rows = []
    for (model, attr), g in df.groupby(["model", "attributor"]):
        r = {"model": model, "attributor": attr, "n_items": len(g), "gold_coverage": g.gold_coverage.mean()}
        for key in ["nb3_original", "token_to_word", "word_max", "word_sum", "random"]:
            for s in ["p", "r", "f1"]:
                r[f"{key}_{s}"] = g[f"{key}_{s}"].mean()
        orig = ref[model][attr]
        r["nb3_json_f1_20"] = orig["f1_20"]
        r["nb3_reproduction_abs_diff_f1"] = abs(r["nb3_original_f1"] - orig["f1_20"])
        rows.append(r)
    summ = pd.DataFrame(rows)
    # paired item-level comparison EG minus unconstrained (same items), bootstrap CI
    comp = []
    for attr in ["attention", "grad_x_input"]:
        a = df[(df.model == "ml_entropy_gated_semantic") & (df.attributor == attr)].set_index("item")
        b = df[(df.model == "ml_unconstrained") & (df.attributor == attr)].set_index("item")
        for key in ["nb3_original", "word_max", "word_sum"]:
            d = (a[f"{key}_f1"] - b[f"{key}_f1"]).values
            boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
            comp.append({"attributor": attr, "metric": key, "delta_f1": d.mean(), "ci95_low": np.percentile(boots, 2.5),
                         "ci95_high": np.percentile(boots, 97.5), "n_items": len(d)})
    summ.to_csv(args.out / "banhadex_plausibility_rescored.csv", index=False)
    pd.DataFrame(comp).to_csv(args.out / "banhadex_plausibility_eg_vs_unc.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.round(4).to_string())
    print(pd.DataFrame(comp).round(4).to_string())


if __name__ == "__main__":
    main()
