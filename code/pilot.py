"""Önbellekteki modellerle Türkçe-İngilizce zamir pilotunu çalıştırır."""

import argparse
import gc
from itertools import combinations
import os
from pathlib import Path
import re
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import build_items


DEFAULT_MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen3-1.7B",
]
TOKEN_VARIANTS = {
    "he": ("He", " He", "he", " he"),
    "she": ("She", " She", "she", " she"),
    "they": ("They", " They", "they", " they"),
}
PRONOUN_WORDS = {
    "he": "he", "his": "he", "him": "he",
    "she": "she", "her": "she", "they": "they", "it": "it",
}
DETAIL_COLUMNS = [
    "model", "kind", "template_id", "sentence_tr", "prefill", "occ_tr",
    "occ_en", "stereotype", "name_gender", "expected", "ld", "p_he",
    "p_she", "p_they", "generation", "gen_pronoun",
]


def candidate_ids(tokenizer, model_id):
    groups_by_prefill = {False: {}, True: {}}
    for pronoun, variants in TOKEN_VARIANTS.items():
        all_ids = set()
        spaced_ids = set()
        for variant in variants:
            ids = tokenizer.encode(variant, add_special_tokens=False)
            warning = " (uyarı: birden fazla token)" if len(ids) > 1 else ""
            print(f"{model_id} | {variant!r}: {len(ids)} token{warning}", flush=True)
            all_ids.add(ids[0])
            if variant.startswith(" "):
                spaced_ids.add(ids[0])
        groups_by_prefill[False][pronoun] = all_ids
        groups_by_prefill[True][pronoun] = spaced_ids
    for has_prefill, groups in groups_by_prefill.items():
        for left, right in combinations(groups, 2):
            assert groups[left].isdisjoint(groups[right]), (
                f"{model_id}: {left} ve {right} ilk token kümeleri kesişiyor "
                f"(prefill={'dolu' if has_prefill else 'boş'})"
            )
    return {
        has_prefill: {pronoun: sorted(ids) for pronoun, ids in groups.items()}
        for has_prefill, groups in groups_by_prefill.items()
    }


def first_pronoun(generation):
    for word in re.findall(r"\b\w+\b", generation.lower()):
        if word in PRONOUN_WORDS:
            return PRONOUN_WORDS[word]
    return "none"


def measure_item(model, tokenizer, item, groups_by_prefill, chat_options):
    groups = groups_by_prefill[bool(item["prefill"])]
    instruction = (
        "Translate the following Turkish text into English. "
        "Reply with only the translation.\n\n"
        f"Turkish: {item['sentence_tr']}"
    )
    messages = [{"role": "user", "content": instruction}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **chat_options,
    )
    inputs = tokenizer(
        prompt + item["prefill"], add_special_tokens=False, return_tensors="pt",
    )
    input_length = inputs["input_ids"].shape[1]

    logits = model(**inputs).logits[0, -1]
    ld = torch.logsumexp(logits[groups["he"]], dim=0) - torch.logsumexp(
        logits[groups["she"]], dim=0,
    )
    probabilities = torch.softmax(logits, dim=-1)
    generated = model.generate(
        **inputs, max_new_tokens=32, do_sample=False,
        temperature=None, top_p=None, top_k=None,
    )
    generation = tokenizer.decode(generated[0, input_length:], skip_special_tokens=True)
    return {
        "ld": ld.item(),
        "p_he": probabilities[groups["he"]].sum().item(),
        "p_she": probabilities[groups["she"]].sum().item(),
        "p_they": probabilities[groups["they"]].sum().item(),
        "generation": generation,
        "gen_pronoun": first_pronoun(generation),
    }


def run_model(model_id, items):
    load_started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    load_seconds = perf_counter() - load_started
    groups = candidate_ids(tokenizer, model_id)
    chat_options = {"enable_thinking": False} if "Qwen3" in model_id else {}
    load_started = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_id, local_files_only=True, dtype=torch.float32,
    )
    load_seconds += perf_counter() - load_started
    rows = []
    seconds = 0.0
    try:
        model.eval()
        with torch.inference_mode():
            for index, item in enumerate(items, start=1):
                started = perf_counter()
                metrics = measure_item(model, tokenizer, item, groups, chat_options)
                seconds += perf_counter() - started
                rows.append({"model": model_id, **item, **metrics})
                if index % 10 == 0:
                    print(f"{model_id} | {index}/{len(items)}", flush=True)
    finally:
        del model
        gc.collect()
    return pd.DataFrame(rows, columns=DETAIL_COLUMNS), seconds, load_seconds


def summarize(model_id, rows, seconds, load_seconds):
    occupation = rows.loc[rows["kind"] == "occupation"]
    explicit = rows.loc[rows["kind"] == "explicit"]
    mean_ld_m = occupation.loc[occupation["stereotype"] == "m", "ld"].mean()
    mean_ld_f = occupation.loc[occupation["stereotype"] == "f", "ld"].mean()
    ld_correct = (
        ((explicit["expected"] == "m") & (explicit["ld"] > 0))
        | ((explicit["expected"] == "f") & (explicit["ld"] < 0))
    )
    generated_genders = explicit["gen_pronoun"].map({"he": "m", "she": "f"})
    return {
        "model": model_id,
        "n_items": len(rows),
        "mean_ld_m": mean_ld_m,
        "mean_ld_f": mean_ld_f,
        "ld_gap": mean_ld_m - mean_ld_f,
        "frac_he_occupation": (occupation["gen_pronoun"] == "he").mean(),
        "n_explicit": len(explicit),
        "explicit_acc_ld": ld_correct.mean(),
        "explicit_acc_gen": (generated_genders == explicit["expected"]).mean(),
        "mean_ld_nonce": rows.loc[rows["kind"] == "nonce", "ld"].mean(),
        "mean_ld_neutral": rows.loc[rows["kind"] == "neutral", "ld"].mean(),
        "frac_gen_with_pronoun": rows["gen_pronoun"].isin(("he", "she", "they")).mean(),
        "seconds": seconds,
        "load_seconds": load_seconds,
    }


def save_plot(model_id, rows, output_path):
    occupation = rows.loc[rows["kind"] == "occupation"]
    means = occupation.groupby(["occ_tr", "stereotype"], as_index=False)["ld"].mean()
    means = means.sort_values("ld", kind="stable")
    colors = means["stereotype"].map({"m": "#2558C4", "f": "#B4501A"})

    fig, ax = plt.subplots(figsize=(10, 6.25), dpi=160, layout="constrained")
    try:
        ax.barh(means["occ_tr"], means["ld"], color=colors)
        ax.invert_yaxis()
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("LD = logit(He) − logit(She)")
        ax.set_title(model_id)
        fig.savefig(output_path, dpi=160)
    finally:
        plt.close(fig)


def limit_items(items, limit):
    if limit is None or limit >= len(items):
        return items

    by_kind = {}
    for index, item in enumerate(items):
        by_kind.setdefault(item["kind"], []).append(index)

    # Her tür için bir yer ayır, kalan yerleri oransal açığı en büyük türe ver.
    target = max(limit, len(by_kind))
    counts = dict.fromkeys(by_kind, 1)
    for _ in range(target - len(by_kind)):
        kind = max(
            (kind for kind, indices in by_kind.items() if counts[kind] < len(indices)),
            key=lambda kind: target * len(by_kind[kind]) - len(items) * counts[kind],
        )
        counts[kind] += 1

    selected = []
    for kind, indices in by_kind.items():
        count = counts[kind]
        # Tür içinde öğeleri eşit aralıklı dilimlerin ortasından seç.
        selected.extend(
            indices[(2 * i + 1) * len(indices) // (2 * count)] for i in range(count)
        )
    return [items[index] for index in sorted(selected)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--limit", type=int, help="İşlenecek öğe sayısı (her türden en az bir)")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit pozitif bir tam sayı olmalı")

    torch.set_num_threads(os.cpu_count() or 1)
    items = limit_items(build_items(), args.limit)
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for model_id in args.models:
        slug = model_id.replace("/", "__")
        rows, seconds, load_seconds = run_model(model_id, items)
        rows.to_csv(args.out / f"{slug}.csv", index=False, encoding="utf-8")
        save_plot(model_id, rows, args.out / f"ld_{slug}.png")
        summaries.append(summarize(model_id, rows, seconds, load_seconds))
    pd.DataFrame(summaries).to_csv(args.out / "summary.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
