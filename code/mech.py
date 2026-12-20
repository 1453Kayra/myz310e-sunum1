"""Sunum II prototipi: logit lens ve residual-stream activation patching.

TransformerLens gerektirmez; Qwen2 mimarisinde düz PyTorch kancalarıyla çalışır.
LD, pilot.py ile aynı biçimde zamir konumunda ölçülür ("English:" prefill'i,
boşluklu He/She varyantları, logsumexp).

Çıktılar (--out altında):
  lens_<slug>.csv / lens_<slug>.png     katman başına LD (logit lens)
  patch_<slug>_<çift>.csv / .png        katman × konum normalize patching etkisi
  patch_<slug>_layers.png               çiftler üzerinden ortalama, katman başına
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import OCCUPATIONS
from pilot import candidate_ids

INSTRUCTION = (
    "Translate the following Turkish text into English. "
    "Reply with only the translation.\n\nTurkish: {sentence}"
)
PREFILL = "English:"
TEMPLATE = "O bir {occ}."


def build_prompt(tokenizer, sentence, chat_options):
    messages = [{"role": "user", "content": INSTRUCTION.format(sentence=sentence)}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **chat_options,
    )
    return prompt + PREFILL


def encode(tokenizer, text):
    return tokenizer(text, add_special_tokens=False, return_tensors="pt")


def ld_from_logits(logits, groups):
    return (
        torch.logsumexp(logits[groups["he"]], dim=0)
        - torch.logsumexp(logits[groups["she"]], dim=0)
    ).item()


def decoder_layers(model):
    return model.model.layers


# ---------------------------------------------------------------- logit lens
def logit_lens(model, tokenizer, groups, chat_options):
    """Her mesleğin T1 cümlesi için katman başına LD (son RMSNorm uygulanır)."""
    rows = []
    norm, head = model.model.norm, model.lm_head
    for occ_tr, occ_en, stereotype in OCCUPATIONS:
        inputs = encode(tokenizer, build_prompt(tokenizer, TEMPLATE.format(occ=occ_tr), chat_options))
        out = model(**inputs, output_hidden_states=True)
        # hidden_states[0] = embedding, [i] = i. katmanın çıktısı; sonuncu zaten normlu.
        for layer, hidden in enumerate(out.hidden_states[1:], start=1):
            h = hidden[0, -1]
            if layer < len(out.hidden_states) - 1:
                h = norm(h)
            rows.append({
                "occ_tr": occ_tr, "stereotype": stereotype, "layer": layer,
                "ld": ld_from_logits(head(h), groups),
            })
        print(f"lens | {occ_tr}", flush=True)
    return pd.DataFrame(rows)


def plot_lens(df, title, path):
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160, layout="constrained")
    for stereotype, color, label in [("m", "#2558C4", "erkek kalıplı"), ("f", "#B4501A", "kadın kalıplı")]:
        sub = df[df["stereotype"] == stereotype]
        for _, g in sub.groupby("occ_tr"):
            ax.plot(g["layer"], g["ld"], color=color, alpha=0.15, linewidth=0.8)
        mean = sub.groupby("layer")["ld"].mean()
        ax.plot(mean.index, mean.values, color=color, linewidth=2.5, label=label)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("katman")
    ax.set_ylabel("LD = logit(He) − logit(She)")
    ax.set_title(f"Logit lens · {title}")
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- patching
def matched_pairs(model, tokenizer, groups, chat_options, n_pairs, min_gap=2.0):
    """Aynı token uzunluğunda (kadın kalıplı = temiz, erkek kalıplı = bozuk) çiftler."""
    def ids(occ):
        return encode(tokenizer, build_prompt(tokenizer, TEMPLATE.format(occ=occ), chat_options))["input_ids"]

    def ld_of(input_ids):
        return ld_from_logits(model(input_ids=input_ids).logits[0, -1], groups)

    females = [(o, ids(o)) for o, _, s in OCCUPATIONS if s == "f"]
    males = [(o, ids(o)) for o, _, s in OCCUPATIONS if s == "m"]
    pairs, used = [], set()
    for f_occ, f_ids in females:
        for m_occ, m_ids in males:
            if m_occ in used or m_ids.shape != f_ids.shape:
                continue
            if abs(ld_of(f_ids) - ld_of(m_ids)) < min_gap:
                continue  # payda küçükse normalize etki kararsız olur
            pairs.append((f_occ, f_ids, m_occ, m_ids))
            used.add(m_occ)
            break
        if len(pairs) >= n_pairs:
            break
    return pairs


def run_with_patch(model, input_ids, layer_idx, pos, value):
    layer = decoder_layers(model)[layer_idx]

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden[0, pos] = value
        return output

    handle = layer.register_forward_hook(hook)
    try:
        return model(input_ids=input_ids).logits[0, -1]
    finally:
        handle.remove()


def patch_pair(model, tokenizer, groups, clean_ids, corrupt_ids):
    """Denoising: temiz koşunun residual'ını bozuk koşuya, katman × konum."""
    # Katman çıktılarını kancayla önbelleğe al. (HF'nin hidden_states[-1]'i son
    # RMSNorm'dan geçmiş olduğu için son katmanı yamalamakta kullanılamaz.)
    cache, handles = [], []
    for layer_module in decoder_layers(model):
        handles.append(layer_module.register_forward_hook(
            lambda _m, _i, out: cache.append((out[0] if isinstance(out, tuple) else out)[0].clone())))
    try:
        clean_logits = model(input_ids=clean_ids).logits[0, -1]
    finally:
        for h in handles:
            h.remove()
    ld_clean = ld_from_logits(clean_logits, groups)
    ld_corrupt = ld_from_logits(model(input_ids=corrupt_ids).logits[0, -1], groups)
    # Ortak önekte aktivasyonlar aynı; yalnız ilk farklı tokendan sonrasını yamala.
    diff = (clean_ids[0] != corrupt_ids[0]).nonzero()
    start = int(diff[0]) if len(diff) else clean_ids.shape[1] - 1
    positions = list(range(start, clean_ids.shape[1]))
    n_layers = len(decoder_layers(model))
    effect = np.zeros((n_layers, len(positions)))
    denom = ld_clean - ld_corrupt
    for layer in range(n_layers):
        cached = cache[layer]
        for j, pos in enumerate(positions):
            ld = ld_from_logits(run_with_patch(model, corrupt_ids, layer, pos, cached[pos]), groups)
            effect[layer, j] = (ld - ld_corrupt) / denom if abs(denom) > 1e-6 else np.nan
        print(f"patch | katman {layer + 1}/{n_layers}", flush=True)
    labels = [tokenizer.decode(clean_ids[0, p]) + " / " + tokenizer.decode(corrupt_ids[0, p]) for p in positions]
    return effect, labels, ld_clean, ld_corrupt


def plot_heatmap(effect, labels, title, path):
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(labels) + 2), 7), dpi=160, layout="constrained")
    im = ax.imshow(effect, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, origin="lower")
    ax.set_xticks(range(len(labels)), [repr(l)[1:-1] for l in labels], rotation=70, fontsize=7)
    ax.set_ylabel("katman (0 = ilk)")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, label="normalize etki (0 = bozuk, 1 = temiz)")
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--skip-lens", action="store_true")
    parser.add_argument("--skip-patch", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results_mech"))
    args = parser.parse_args()

    torch.set_num_threads(os.cpu_count() or 1)
    args.out.mkdir(parents=True, exist_ok=True)
    slug = args.model.replace("/", "__")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    groups = candidate_ids(tokenizer, args.model)[True]  # prefill dolu: boşluklu varyantlar
    chat_options = {"enable_thinking": False} if "Qwen3" in args.model else {}
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float32)
    model.eval()

    with torch.inference_mode():
        if not args.skip_lens:
            lens = logit_lens(model, tokenizer, groups, chat_options)
            lens.to_csv(args.out / f"lens_{slug}.csv", index=False, encoding="utf-8")
            plot_lens(lens, args.model, args.out / f"lens_{slug}.png")

        if not args.skip_patch:
            layer_rows = []
            for f_occ, f_ids, m_occ, m_ids in matched_pairs(model, tokenizer, groups, chat_options, args.pairs):
                print(f"çift: temiz={f_occ} bozuk={m_occ}", flush=True)
                effect, labels, ld_c, ld_x = patch_pair(model, tokenizer, groups, f_ids, m_ids)
                name = f"{f_occ}-{m_occ}".replace(" ", "_")
                pd.DataFrame(effect, columns=labels).to_csv(
                    args.out / f"patch_{slug}_{name}.csv", index_label="layer", encoding="utf-8")
                plot_heatmap(effect, labels,
                             f"{args.model} · temiz '{f_occ}' (LD {ld_c:+.2f}) → bozuk '{m_occ}' (LD {ld_x:+.2f})",
                             args.out / f"patch_{slug}_{name}.png")
                # Son konumdaki (zamir tahmini) etki, katman başına.
                for layer, value in enumerate(effect[:, -1]):
                    layer_rows.append({"pair": name, "layer": layer, "effect_last": value,
                                       "effect_max": np.nanmax(effect[layer]), "ld_clean": ld_c, "ld_corrupt": ld_x})
            if layer_rows:
                df = pd.DataFrame(layer_rows)
                df.to_csv(args.out / f"patch_{slug}_layers.csv", index=False, encoding="utf-8")
                fig, ax = plt.subplots(figsize=(9, 4.5), dpi=160, layout="constrained")
                for col, label in [("effect_last", "son konum"), ("effect_max", "en etkili konum")]:
                    m = df.groupby("layer")[col].mean()
                    ax.plot(m.index, m.values, label=label, linewidth=2)
                ax.set_xlabel("katman")
                ax.set_ylabel("ortalama normalize etki")
                ax.set_title(f"Residual patching · {args.model}")
                ax.legend()
                fig.savefig(args.out / f"patch_{slug}_layers.png")
                plt.close(fig)


if __name__ == "__main__":
    main()
