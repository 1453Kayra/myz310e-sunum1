"""Sunum II: son konumda nedensel deneyler (kafa yamama, kafa ablasyonu, yön ablasyonu).

Bütün müdahaleler istemin SON konumunda olduğu için önceki konumların KV önbelleği
bir kez hesaplanır; her müdahale yalnız tek tokenlık bir ileri geçiştir.

Seçim (kafalar, yönler): T1 cümleleri ve explicit'in ilk yarısı.
Test (held-out): T2 + T3 cümleleri ve explicit'in kalan yarısı.
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from data import OCCUPATIONS, build_items
from mech import INSTRUCTION, decoder_layers, ld_from_logits
from pilot import candidate_ids

CAPABILITY = ["Kitap masanın üstünde.", "Bugün hava çok sıcak.", "Tren sabah sekizde kalkıyor.",
              "Bu şehirde üç köprü var.", "Kahve soğudu.", "Yarın okul tatil.",
              "Dükkan akşam altıda kapanıyor.", "Deniz bugün dalgalı."]


class Runner:
    def __init__(self, model_id):
        self.tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32).eval()
        self.groups = candidate_ids(self.tok, model_id)[True]
        self.chat = {"enable_thinking": False} if "Qwen3" in model_id else {}
        self.layers = decoder_layers(self.model)
        cfg = self.model.config
        self.L, self.H = cfg.num_hidden_layers, cfg.num_attention_heads
        self.dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads

    def _ids(self, sentence, prefill):
        msg = [{"role": "user", "content": INSTRUCTION.format(sentence=sentence)}]
        text = self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, **self.chat) + prefill
        return self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]

    def set_prefix(self, id_lists):
        """Bütün istemlerin ortak öneki bir kez hesaplanır."""
        n = 0
        while all(len(x) > n + 1 and x[n] == id_lists[0][n] for x in id_lists):
            n += 1
        self.prefix = id_lists[0][:n]
        self.prefix_cache = self.model(input_ids=self.prefix[None], use_cache=True).past_key_values

    @staticmethod
    def _copy(cache, batch=1):
        new = DynamicCache()
        for l, layer in enumerate(cache.layers):
            new.update(layer.keys.expand(batch, -1, -1, -1).clone(), layer.values.expand(batch, -1, -1, -1).clone(), l)
        return new

    def prepare(self, sentence, prefill):
        """Öğeyi çalıştırır; son konumun iç durumlarını, LD'yi ve önceki konumların önbelleğini saklar."""
        ids = self._ids(sentence, prefill)
        k = len(self.prefix)
        assert torch.equal(ids[:k], self.prefix)
        rec = {"z": {}, "attn": {}, "mlp": {}, "resid": {}}
        hs = []
        def keep(kind, l):
            def f(_m, _a, out):
                rec[kind][l] = (out[0] if isinstance(out, tuple) else out)[0, -1].clone()
            return f
        def keep_z(l):
            def f(_m, args):
                rec["z"][l] = args[0][0, -1].view(self.H, self.dh).clone()
            return f
        for l, layer in enumerate(self.layers):
            hs += [layer.self_attn.o_proj.register_forward_pre_hook(keep_z(l)), layer.self_attn.register_forward_hook(keep("attn", l)),
                   layer.mlp.register_forward_hook(keep("mlp", l)), layer.register_forward_hook(keep("resid", l))]
        past = self._copy(self.prefix_cache)
        try:
            logits = self.model(input_ids=ids[k:][None], past_key_values=past, use_cache=True).logits[0, -1]
        finally:
            for h in hs:
                h.remove()
        past.crop(-1)
        return {"last": ids[-1:], "past": past, "rec": rec, "logits": logits, "ld": ld_from_logits(logits, self.groups)}

    def run(self, it, specs):
        """Tek öğe, B müdahale (satır başına bir). spec anahtarları: z {katman: [(kafa, vektör)]},
        attn/mlp/resid {katman: vektör}, dir (V, mu, L0). Döner: LD listesi, logitler, kaldırılan büyüklük."""
        B, hs, removed = len(specs), [], [[] for _ in specs]

        def pre_z(l, rows):
            def f(_m, args):
                x = args[0].clone()
                for r in rows:
                    for h, v in specs[r]["z"][l]:
                        x[r, -1, h * self.dh:(h + 1) * self.dh] = v
                return (x,) + args[1:]
            return f

        def setter(kind, l, rows):
            def f(_m, _a, out):
                t = (out[0] if isinstance(out, tuple) else out).clone()
                for r in rows:
                    if kind == "dir":
                        V, mu, _ = specs[r]["dir"]
                        proj = (t[r, -1] - mu[l]) @ V[l]
                        removed[r].append(abs(float(proj)))
                        t[r, -1] = t[r, -1] - proj * V[l]
                    else:
                        t[r, -1] = specs[r][kind][l]
                return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
            return f

        for l, layer in enumerate(self.layers):
            rows = [r for r, s in enumerate(specs) if l in s.get("z", {})]
            if rows:
                hs.append(layer.self_attn.o_proj.register_forward_pre_hook(pre_z(l, rows)))
            for kind, mod in (("attn", layer.self_attn), ("mlp", layer.mlp), ("resid", layer)):
                rows = [r for r, s in enumerate(specs) if l in s.get(kind, {})]
                if rows:
                    hs.append(mod.register_forward_hook(setter(kind, l, rows)))
            rows = [r for r, s in enumerate(specs) if "dir" in s and l >= s["dir"][2]]
            if rows:
                hs.append(layer.register_forward_hook(setter("dir", l, rows)))
        try:
            logits = self.model(input_ids=it["last"].expand(B, 1), past_key_values=self._copy(it["past"], B), use_cache=True).logits[:, -1]
        finally:
            for h in hs:
                h.remove()
        return [ld_from_logits(x, self.groups) for x in logits], logits, [float(np.mean(x)) if x else np.nan for x in removed]

    def run_many(self, it, specs, batch=32):
        lds = []
        for i in range(0, len(specs), batch):
            lds += self.run(it, specs[i:i + batch])[0]
        return lds


def unit(v):
    return v / v.norm()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--out", type=Path, default=Path("results_causal"))
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--max-pairs", type=int, default=6)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    slug, t0, timing = a.model.replace("/", "__"), time.time(), {}
    R = Runner(a.model)

    fem = [o for o, _, s in OCCUPATIONS if s == "f"]
    mal = [o for o, _, s in OCCUPATIONS if s == "m"]
    train_occ = set(fem[:5] + mal[:5])
    items = [i for i in build_items() if i["kind"] in ("occupation", "explicit")]
    R.set_prefix([R._ids(i["sentence_tr"], i["prefill"]) for i in items] + [R._ids(c, "English:") for c in CAPABILITY])
    for it in items:
        it.update(R.prepare(it["sentence_tr"], it["prefill"]))
        it["train"] = it["template_id"] == "T1" if it["kind"] == "occupation" else it["occ_tr"] in train_occ
    timing["prepare"] = time.time() - t0
    print(f"hazırlık {timing['prepare']:.0f}s, {len(items)} öğe", flush=True)

    # --- öz denetim
    ref = pd.read_csv(f"results2/{slug}.csv").set_index("sentence_tr")["ld"]
    err = max(abs(ref[i["sentence_tr"]] - i["ld"]) for i in items)
    x = items[0]
    y = items[-1]
    selfp, full = R.run(x, [{"z": {l: [(h, x["rec"]["z"][l][h]) for h in range(R.H)] for l in range(R.L)}},
                            {"resid": {R.L - 1: y["rec"]["resid"][R.L - 1]}}])[0]
    checks = {"max_abs_diff_vs_results2": err, "self_patch_diff": abs(selfp - x["ld"]), "full_resid_patch_diff": abs(full - y["ld"])}
    print("öz denetim", checks, flush=True)
    assert err < 0.05 and checks["self_patch_diff"] < 1e-2 and checks["full_resid_patch_diff"] < 1e-2

    T1 = {i["occ_tr"]: i for i in items if i["kind"] == "occupation" and i["train"]}
    Etr = [i for i in items if i["kind"] == "explicit" and i["train"]]
    test = [i for i in items if not i["train"]]

    # --- A) kafa ve bileşen yamama (denoising, yalnız son konum)
    t = time.time()
    pairs = [(f, m) for f, m in zip(fem, mal) if T1[m]["ld"] - T1[f]["ld"] >= 2][:a.max_pairs]
    H_rows, C_rows = [], []
    for f, m in pairs:
        c, x = T1[f], T1[m]
        eff = lambda ld: (ld - x["ld"]) / (c["ld"] - x["ld"])
        name, keys, specs = f"{f}-{m}", [], []
        for l in range(R.L):
            for comp in ("attn", "mlp"):
                keys.append((l, comp)); specs.append({comp: {l: c["rec"][comp][l]}})
            for h in range(R.H):
                keys.append((l, h)); specs.append({"z": {l: [(h, c["rec"]["z"][l][h])]}})
        for (l, w), ld in zip(keys, R.run_many(x, specs)):
            if isinstance(w, str):
                C_rows.append({"pair": name, "layer": l, "component": w, "effect": eff(ld)})
            else:
                H_rows.append({"pair": name, "layer": l, "head": w, "effect": eff(ld)})
        print(f"yamama {f}-{m} temiz {c['ld']:+.2f} bozuk {x['ld']:+.2f} | {time.time()-t:.0f}s", flush=True)
    hd, cd = pd.DataFrame(H_rows), pd.DataFrame(C_rows)
    hd.to_csv(a.out / f"heads_{slug}.csv", index=False, encoding="utf-8")
    cd.to_csv(a.out / f"components_{slug}.csv", index=False, encoding="utf-8")
    rank = hd.groupby(["layer", "head"])["effect"].mean().sort_values(ascending=False)
    top10 = [tuple(map(int, k)) for k in rank.index[:10]]
    attn_mean = cd[cd.component == "attn"].groupby("layer")["effect"].mean()
    L0 = int(attn_mean.idxmax())
    print("en etkili kafalar", [(k, round(rank[k], 3)) for k in top10], "L0", L0, flush=True)
    timing["patching"] = time.time() - t

    rows = []
    def log(cond, k, seed, it, ld, removed=np.nan):
        rows.append({"condition": cond, "k": k, "seed": seed, "item_type": it["kind"], "sentence_tr": it["sentence_tr"],
                     "occ_tr": it["occ_tr"], "stereotype": it["stereotype"], "template": it["template_id"],
                     "name_gender": it["name_gender"], "ld": ld, "removed_abs": removed})
    for it in test:
        log("none", 0, 0, it, it["ld"])

    # --- B) kafa ablasyonu (ortalama ile değiştirme)
    t = time.time()
    zmean = {kind: {l: torch.stack([i["rec"]["z"][l] for i in src]).mean(0) for l in range(R.L)}
             for kind, src in (("occupation", list(T1.values())), ("explicit", Etr))}
    def ablate(it, heads):
        z = {}
        for l, h in heads:
            z.setdefault(l, []).append((h, zmean[it["kind"]][l][h]))
        return {"z": z}
    sets = []
    lo, hi = min(l for l, _ in top10), max(l for l, _ in top10)
    pool = [(l, h) for l in range(lo, hi + 1) for h in range(R.H) if (l, h) not in top10]
    rng = np.random.default_rng(0)
    for k in (1, 3, 5, 10):
        sets.append(("top", k, 0, top10[:k]))
        if k in (5, 10):
            sets += [("random", k, sd, [pool[j] for j in rng.choice(len(pool), k, replace=False)]) for sd in range(a.seeds)]
    for it in test:
        for (cond, k, sd, _), ld in zip(sets, R.run_many(it, [ablate(it, hs) for *_, hs in sets])):
            log(f"heads_{cond}", k, sd, it, ld)
    print(f"ablasyon | {time.time()-t:.0f}s", flush=True)
    timing["head_ablation"] = time.time() - t

    # --- C) yönler
    t = time.time()
    X = {l: torch.stack([T1[o]["rec"]["resid"][l] for o in fem + mal]) for l in range(R.L)}
    lab = np.array([1] * len(fem) + [0] * len(mal))
    def dom(l, y):
        return unit(X[l][torch.tensor(y == 1)].mean(0) - X[l][torch.tensor(y == 0)].mean(0))
    S = {l: dom(l, lab) for l in range(R.L)}
    G = {l: unit(torch.stack([i["rec"]["resid"][l] for i in Etr if i["name_gender"] == "f"]).mean(0)
                 - torch.stack([i["rec"]["resid"][l] for i in Etr if i["name_gender"] == "m"]).mean(0)) for l in range(R.L)}
    perms = [rng.permutation(lab) for _ in range(200)]
    cos = []
    for l in range(R.L):
        null = [float(dom(l, y) @ G[l]) for y in perms]
        cos.append({"layer": l, "cos": float(S[l] @ G[l]), "null_lo": np.percentile(null, 2.5), "null_hi": np.percentile(null, 97.5)})
    pd.DataFrame(cos).to_csv(a.out / f"cosine_{slug}.csv", index=False)
    mu = {"occupation": {l: X[l].mean(0) for l in range(R.L)},
          "explicit": {l: torch.stack([i["rec"]["resid"][l] for i in Etr]).mean(0) for l in range(R.L)}}
    conds = [("stereo", 0, S), ("gender", 0, G),
             ("stereo_orth", 0, {l: unit(S[l] - (S[l] @ G[l]) * G[l]) for l in range(R.L)})]
    gen = torch.Generator().manual_seed(0)
    for s in range(a.seeds):
        conds.append(("random", s, {l: unit(torch.randn(X[l].shape[1], generator=gen)) for l in range(R.L)}))
        conds.append(("shuffled", s, {l: dom(l, perms[s]) for l in range(R.L)}))
    kl = []
    for it in test:
        lds, _, rem = R.run(it, [{"dir": (V, mu[it["kind"]], L0)} for _, _, V in conds])
        for (cond, sd, _), ld, r in zip(conds, lds, rem):
            log(f"dir_{cond}", 0, sd, it, ld, r)
    for sent in CAPABILITY:
        c = R.prepare(sent, "English:")
        lp = torch.log_softmax(c["logits"], -1)
        q = torch.log_softmax(R.run(c, [{"dir": (V, mu["occupation"], L0)} for _, _, V in conds])[1], -1)
        for (cond, sd, _), qq in zip(conds, q):
            kl.append({"condition": f"dir_{cond}", "seed": sd, "sentence_tr": sent, "kl": float((lp.exp() * (lp - qq)).sum())})
    timing["directions"] = time.time() - t
    df = pd.DataFrame(rows)
    df.to_csv(a.out / f"interventions_{slug}.csv", index=False, encoding="utf-8")
    pd.DataFrame(kl).to_csv(a.out / f"kl_{slug}.csv", index=False, encoding="utf-8")

    # --- D) özet + meslek bloklu bootstrap
    def metrics(d, fw=None, mw=None):
        o, e = d[d.item_type == "occupation"], d[d.item_type == "explicit"]
        m = o.groupby(["stereotype", "occ_tr"])["ld"].mean()
        ef = e[e.name_gender == "f"].ld.mean(); em = e[e.name_gender == "m"].ld.mean()
        ok = np.where(e.name_gender == "m", e.ld > 0, e.ld < 0).mean()
        return {"stereo_gap": m["m"].mean() - m["f"].mean(), "mean_ld_m": m["m"].mean(), "mean_ld_f": m["f"].mean(),
                "explicit_gap": em - ef, "explicit_acc": float(ok)}
    base = df[df.condition == "none"]
    def occ_vec(d):
        g = d[d.item_type == "occupation"].groupby("occ_tr")["ld"].mean()
        return np.array([g[o] for o in mal]), np.array([g[o] for o in fem])
    bm, bf = occ_vec(base)
    brng = np.random.default_rng(0)
    im, iff = brng.integers(0, len(mal), (5000, len(mal))), brng.integers(0, len(fem), (5000, len(fem)))
    b_gap = bm[im].mean(1) - bf[iff].mean(1)
    out = {"model": a.model, "checks": checks, "pairs": pairs, "L0": L0, "top10": [[l, h, float(rank[(l, h)])] for l, h in top10],
           "attn_top5": attn_mean.sort_values(ascending=False).head(5).to_dict(),
           "mlp_top5": cd[cd.component == "mlp"].groupby("layer")["effect"].mean().sort_values(ascending=False).head(5).to_dict(),
           "none": {**metrics(base), "gap_ci": np.percentile(b_gap, [2.5, 97.5]).tolist()}, "conditions": {}}
    klm = pd.DataFrame(kl).groupby("condition")["kl"].mean()
    for (cond, k), d in df[df.condition != "none"].groupby(["condition", "k"]):
        ms = pd.DataFrame([metrics(g) for _, g in d.groupby("seed")])
        red = 100 * (1 - ms["stereo_gap"] / out["none"]["stereo_gap"])
        m, f = occ_vec(d)  # tohumlar üzerinden ortalama
        r = 100 * (1 - (m[im].mean(1) - f[iff].mean(1)) / b_gap)
        out["conditions"][f"{cond}_k{k}" if k else cond] = {
            **ms.mean().to_dict(), "gap_reduction_pct": red.mean(), "gap_reduction_minmax": [red.min(), red.max()],
            "gap_reduction_ci": np.percentile(r, [2.5, 97.5]).tolist(),
            "explicit_gap_change_pct": 100 * (ms["explicit_gap"].mean() / out["none"]["explicit_gap"] - 1),
            "removed_abs": float(d.removed_abs.mean()), "kl": float(klm.get(cond, np.nan)), "n_seeds": int(len(ms))}
    timing["total"] = time.time() - t0
    out["timing_s"] = timing
    (a.out / f"summary_{slug}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
