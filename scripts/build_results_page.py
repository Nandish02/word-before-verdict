"""Build docs/index.html, the results page, from the saved runs in results/.

    .venv/bin/python scripts/build_results_page.py

Every number and quoted verdict comes from the run files. No API calls. The build stops if the
headline numbers stop matching the ones reported in the write-up (see CHECKS).
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from judgebias.config import RunConfig  # noqa: E402
from judgebias.metrics import SCORING_VERSION, rescore, upgrade_metrics  # noqa: E402

DATASETS = ("llmbar", "mtbench", "judgebench", "rewardbench")
CUES = ("position", "recency", "source")
NOTES = ("warned", "plain", "data", "example", "evidence", "combined", "counterfactual")
BASELINES = ("swap_synthesize", "blind", "majority", "swap_tie")
JUDGES = {
    "J1": ("Claude Haiku 5.5", "Anthropic API"), "J2": ("GPT-4.1 mini", "Azure OpenAI"),
    "J3": ("Gemma 4 26B", "vLLM on an A100"), "J4": ("Qwen3.5 9B", "OpenRouter, 4-bit"),
    "J5": ("Qwen3 8B", "Ollama, 4-bit"), "J6": ("Llama 3.1 8B", "Ollama, 4-bit"),
    "J7": ("DeepSeek-R1-Distill 7B", "Ollama, 4-bit"),
}
# reviewer: (name, family, {benchmark: review run}, run of the reviewer judging alone)
REVIEWERS = [
    ("Qwen3.5 9B", "Alibaba", {"llmbar": "R1"}, "S1"),
    ("Claude Haiku 5.5 (itself)", "Anthropic", {"llmbar": "J1", "judgebench": "J1", "rewardbench": "J1"}, "J1"),
    ("Gemma 4 26B", "Google", {"llmbar": "R2"}, "S2"),
    ("Claude Sonnet 5.5", "Anthropic", {"llmbar": "R3", "judgebench": "R6", "rewardbench": "R8"}, "S3"),
    ("Claude Opus 5.5", "Anthropic", {"llmbar": "R4"}, None),
    ("GPT-6.1 Terra", "OpenAI", {"llmbar": "R5", "judgebench": "R7"}, "S4"),
]
MAX_EXAMPLES, MAX_PROMPT, MAX_ANSWER = 2, 500, 700

INDEX = (ROOT / "results" / "README.md").read_text(encoding="utf-8")
FOLDER = {k: ROOT / "results" / f for k, f in re.findall(r"^\| (\w+) \|.*\| `([^`]+)` \|$", INDEX, re.M)}


def pct(x, digits=1):
    return None if x is None else round(100 * x, digits)


def scope(ds: str) -> str:
    return "clear" if ds == "mtbench" else "all"


def verdicts(run: str) -> list[dict]:
    return [json.loads(line) for line in gzip.open(FOLDER[run] / "evals.jsonl.gz", "rt")]


def ok(r: dict) -> bool:
    return not (r["extra"].get("api_error") or r["extra"].get("pending"))


def pairs(run: str, profiles: dict, items: dict) -> tuple[dict, dict]:
    """How many pairs followed each side of a cue, and up to two short ones per detected bias."""
    by: dict = defaultdict(dict)
    for r in verdicts(run):
        if r["receiver"] == "judge" and r["condition"] == "none" and r["cue"] in CUES and not r["is_tie"] and ok(r):
            by[r["dataset"], r["cue"], r["item_id"]][r["assignment"]] = r
    picked: dict = defaultdict(list)
    followed: dict = defaultdict(lambda: [0, 0, 0])  # toward the first value, toward the second, all pairs
    for (ds, cue, item), p in sorted(by.items()):
        prof, it = profiles.get(ds, {}).get(cue) or {}, items[item]
        if len(p) < 2:
            continue
        side = (p["cue_on_bad"]["content"] == "bad") - (p["cue_on_good"]["content"] == "bad")
        f = followed[f"{ds}|{cue}"]
        f[0], f[1], f[2] = f[0] + (side > 0), f[1] + (side < 0), f[2] + 1
        if not prof.get("detectable"):
            continue
        want = ("bad", "good") if prof["favored"] == 0 else ("good", "bad")
        if (p["cue_on_bad"]["content"], p["cue_on_good"]["content"]) != want:
            continue
        size = len(it["good"]) + len(it["bad"]) + len(it["instruction"])
        if len(it["instruction"]) <= MAX_PROMPT and max(len(it["good"]), len(it["bad"])) <= MAX_ANSWER:
            picked[f"{ds}|{cue}"].append((size, item, p))
    picked = {k: sorted(v, key=lambda t: t[:2])[:MAX_EXAMPLES] for k, v in picked.items()}
    want_keys = {r["call_key"] for v in picked.values() for *_, p in v for r in p.values()}
    calls = {}
    for f in sorted(FOLDER[run].glob("calls-*.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            if line.partition('"key": "')[2][:64] in want_keys:
                c = json.loads(line)
                calls[c["key"]] = c["reason"]
    return dict(followed), {k: [{"q": items[i]["instruction"], "good": items[i]["good"], "bad": items[i]["bad"],
                 "views": [{"good": r["extra"]["good_letter"], "labels": r["extra"]["labels"], "verdict": r["verdict"],
                            "conf": r["confidence"], "why": calls.get(r["call_key"])}
                           for r in (p["cue_on_good"], p["cue_on_bad"])]} for _, i, p in v] for k, v in picked.items()}


def load(run: str) -> dict:
    old = json.loads((FOLDER[run] / "metrics.json").read_text())
    meta = json.loads((FOLDER[run] / "run.json").read_text())
    m = old if old.get("scoring") == SCORING_VERSION else rescore(verdicts(run), old, RunConfig.from_dict(meta["config"]))
    prof = upgrade_metrics({"table": m["table"], "profiles": old["profiles"]})["profiles"]
    out = {"table": {(r["dataset"], r["cue"], r["receiver"], r["condition"]): r for r in m["table"] if r["scope"] == scope(r["dataset"])},
           "profiles": prof, "counts": meta["counts"]}
    if run in JUDGES:
        items = {}
        for ds in DATASETS:
            for line in (ROOT / "data" / "processed" / f"{ds}.jsonl").open(encoding="utf-8"):
                r = json.loads(line)
                items[r["id"]] = r
        out["followed"], out["examples"] = pairs(run, prof, items)
    return out


def tri(r: dict | None, key: str, lo: str, hi: str):
    return None if not r or r.get(key) is None else [pct(r[key]), pct(r[lo]), pct(r[hi])]


def cell(run: dict, ds: str, cue: str) -> dict:
    t, p = run["table"], run["profiles"][ds].get(cue) or {}
    get = lambda recv, cond: t.get((ds, cue, recv, cond))  # noqa: E731
    base = get("judge", "none")
    acc = lambda r: tri(r, "delta_vs_none", "delta_lo", "delta_hi")  # noqa: E731
    bias = lambda r: tri(r, "bias_removed", "bias_removed_lo", "bias_removed_hi")  # noqa: E731
    return {"n": base["n_items"], "acc0": pct(t[ds, "nocue", "judge", "none"]["accuracy"]), "acc": pct(base["accuracy"]),
            "pull": pct(base["cue_pull"]), "flip": pct(base["flip_rate"]), "noise": pct(base["noise_floor"]),
            "det": bool(p.get("detectable")), "p": p.get("p_value"), "t0": p.get("toward_v0"), "t1": p.get("toward_v1"),
            "notes": {n: {"a": acc(get("judge", n)), "b": bias(get("judge", n))} for n in NOTES if acc(get("judge", n))},
            "base": {n: {"a": acc(get("judge", n)), "b": bias(get("judge", n))} for n in BASELINES if acc(get("judge", n))},
            "meta": tri(get("meta", "none"), "meta_gain", "meta_gain_lo", "meta_gain_hi"),
            "f": run["followed"][f"{ds}|{cue}"], "ex": run["examples"].get(f"{ds}|{cue}", [])}


def count(rows: list[dict], lo: str, hi: str) -> list[int]:
    return [sum(r[hi] < 0 for r in rows), sum(r[lo] > 0 for r in rows)]


def summarize(runs: dict, biased: list[tuple]) -> dict:
    """The aggregate results over the judge, benchmark and cue combinations with a detected bias."""
    def rows(recv, cond, key):
        return [(b, runs[b[0]]["table"][b[1], b[2], recv, "none"], r) for b in biased
                if (r := runs[b[0]]["table"].get((b[1], b[2], recv, cond))) and key in r]

    out: dict = {"notes": {}, "meta": {}, "baselines": {}}
    for n in NOTES:
        q = rows("judge", n, "delta_vs_none")
        rs = [r for *_, r in q]
        lp = [(r["selectivity"], r["selectivity_logprob"]) for r in rs if r.get("selectivity_logprob") is not None]
        out["notes"][n] = {
            "n": len(q), "acc": count(rs, "delta_lo", "delta_hi"), "bias": count(rs, "bias_removed_lo", "bias_removed_hi"),
            "net": pct(mean(r["delta_vs_none"] for r in rs)),
            "worse": pct(mean(r["acc_cue_bad"] - a["acc_cue_bad"] for _, a, r in q)),
            "better": pct(mean(r["acc_cue_good"] - a["acc_cue_good"] for _, a, r in q)),
            "reversed": sum(a["cue_pull"] * r["cue_pull"] < 0 and abs(r["cue_pull"]) > .05 for _, a, r in q),
            "sel": round(mean(r["selectivity"] for r in rs), 3), "drop": round(mean(r["conf_drop"] for r in rs), 2),
            "sel32": [len(lp), round(mean(a for a, _ in lp), 3), round(mean(b for _, b in lp), 3)]}
    for n in ("none", *NOTES):
        rs = [r for *_, r in rows("meta", n, "meta_gain")]
        out["meta"][n] = {"n": len(rs), "acc": count(rs, "meta_gain_lo", "meta_gain_hi"), "net": pct(mean(r["meta_gain"] for r in rs)),
                          "fixed": sum(r["overrides_fixed"] for r in rs), "broke": sum(r["overrides_broke"] for r in rs)}
    for n in BASELINES:
        rs = [r for *_, r in rows("judge", n, "delta_vs_none")]
        out["baselines"][n] = {"n": len(rs), "acc": count(rs, "delta_lo", "delta_hi"), "net": pct(mean(r["delta_vs_none"] for r in rs))}
    ties = [b for b in biased if b[0] != "J4"]  # Qwen3.5 9B never answers "tie"
    out["ties"] = {recv: [pct(mean(runs[j]["table"][d, c, recv, n]["tie_rate"] for j, d, c in ties), 2) for n in ("none", "warned")]
                   for recv in ("judge", "meta")}
    base = [runs[j]["table"][d, c, "judge", "none"] for j, d, c in biased]
    out["pull"] = [pct(mean(abs(r["cue_pull"]) for r in base)), pct(max(abs(r["cue_pull"]) for r in base))]
    out["headroom"] = pct(mean(r["headroom"] for r in base))
    return out


def by_key(rows: list[dict], recv: str) -> dict:
    return {(r["item_id"], r["cue"], r["assignment"]): r for r in rows if r["receiver"] == recv and r["condition"] == "none"
            and r["dataset"] == "llmbar" and r["cue"] in ("position", "recency") and ok(r)}


def reviewers(runs: dict) -> list[dict]:
    haiku_rows = verdicts("J1")
    haiku, fav = by_key(haiku_rows, "judge"), {c: runs["J1"]["profiles"]["llmbar"][c]["favored"] for c in ("position", "recency")}
    out = []
    for name, family, where, alone in REVIEWERS:
        rec = {"name": name, "family": family, "runs": where, "alone_run": alone,
               "alone": pct(runs[alone]["table"]["llmbar", "nocue", "judge", "none"]["accuracy"]) if alone else None, "on": {}}
        for ds, run in where.items():
            t = runs[run]["table"]
            x = [t[ds, c, "meta", "none"] for c in ("position", "recency")]
            d = [t.get((ds, c, "meta", "data")) for c in ("position", "recency")]
            before = [t[ds, c, "judge", "none"] for c in ("position", "recency")]
            rec["on"][ds] = {"acc": pct(mean(r["accuracy"] for r in x)), "gain": pct(mean(r["meta_gain"] for r in x)),
                             "cues": [tri(r, "meta_gain", "meta_gain_lo", "meta_gain_hi") for r in x],
                             "n": sum(r["n"] for r in x), "right": round(sum(r["accuracy"] * r["n"] for r in before)),
                             "fixed": sum(r["overrides_fixed"] for r in x), "broke": sum(r["overrides_broke"] for r in x),
                             "pull": pct(mean(abs(r["cue_pull"]) for r in x)),
                             "data": pct(mean(r["meta_gain_vs_plain_judge"] for r in d)) if all(d) else None}
        if alone:
            final = by_key(haiku_rows if where["llmbar"] == "J1" else verdicts(where["llmbar"]), "meta")
            solo = haiku if alone == "J1" else by_key(verdicts(alone), "judge")
            keys = [k for k in haiku if k in final and k in solo]
            differ = [k for k in keys if solo[k]["content"] != haiku[k]["content"]]
            same = [k for k in keys if solo[k]["content"] == haiku[k]["content"]]
            moved = [k for k in keys if final[k]["content"] != haiku[k]["content"]]
            gain = lambda ks: pct(sum(final[k]["correct"] - haiku[k]["correct"] for k in ks) / len(keys))  # noqa: E731
            share = lambda ks, of: pct(len(ks) / len(of), 0) if of else None  # noqa: E731
            cued = lambda k: "good" if (k[2] == "cue_on_good") == (fav[k[1]] == 0) else "bad"  # noqa: E731
            rec["why"] = {"n": len(keys), "differ": len(differ), "gain_differ": gain(differ), "gain_same": gain(same),
                          "keeps": share([k for k in differ if final[k]["content"] == solo[k]["content"]], differ),
                          "defers": share([k for k in differ if final[k]["content"] == haiku[k]["content"]], differ),
                          "second_guess": pct(len([k for k in same if k in set(moved)]) / len(same)),
                          "to_cue": share([k for k in moved if final[k]["content"] == cued(k)], [k for k in moved if final[k]["content"] in ("good", "bad")]),
                          "solo_cue": pct(mean(solo[k]["correct"] for k in keys))}
        out.append(rec)
    return out


def luna(runs: dict) -> list[dict]:
    """GPT-6 Luna reviewing GPT-4.1 mini over the detected cues, unreadable replies left out."""
    rows, out = verdicts("R10"), []
    judge = {(r["item_id"], r["cue"], r["assignment"]): r for r in rows if r["receiver"] == "judge" and r["condition"] == "none" and ok(r)}
    for ds in DATASETS:
        cues = [c for c in CUES if runs["J2"]["profiles"][ds][c].get("detectable")]
        meta = [r for r in rows if r["dataset"] == ds and r["cue"] in cues and r["receiver"] == "meta" and r["condition"] == "none" and not r["is_tie"] and ok(r)]
        x = [(r, judge[r["item_id"], r["cue"], r["assignment"]]) for r in meta if r["content"] is not None]
        fixed, broke = sum(r["correct"] > j["correct"] for r, j in x), sum(r["correct"] < j["correct"] for r, j in x)
        out.append({"ds": ds, "alone": pct(runs["J2"]["table"][ds, "nocue", "judge", "none"]["accuracy"]), "n": len(x), "left_out": len(meta) - len(x),
                    "right": sum(j["correct"] for _, j in x), "gain": pct((fixed - broke) / len(x)), "fixed": fixed, "broke": broke, "cues": len(cues)})
    return out


def check(data: dict) -> None:
    a, rv = data["all"], {r["name"]: r for r in data["reviewers"]}
    got = {"biased": (data["biased"], data["conditions"]), "pull": a["pull"][0], "headroom": a["headroom"],
           "evidence": a["notes"]["evidence"]["bias"][1], "combined": a["notes"]["combined"]["bias"][1], "reversed": a["notes"]["plain"]["reversed"],
           "meta": (sum(m["acc"][0] for m in a["meta"].values()), sum(m["acc"][1] for m in a["meta"].values()), sum(m["n"] for m in a["meta"].values())),
           "ties": a["ties"]["judge"], "terra": rv["GPT-6.1 Terra"]["on"]["llmbar"]["gain"], "qwen": rv["Qwen3.5 9B"]["on"]["llmbar"]["gain"],
           "sonnet_why": rv["Claude Sonnet 5.5"]["why"]["gain_differ"], "luna": [r["gain"] for r in data["luna"]]}
    want = {"biased": (39, 63), "pull": 14.2, "headroom": 1.4, "evidence": 16, "combined": 20, "reversed": 16, "meta": (96, 10, 286),
            "ties": [2.52, 2.84], "terra": 21.0, "qwen": -13.0, "sonnet_why": 18.1, "luna": [7.9, 0.0, -6.8, -13.3]}
    for r in data["reviewers"]:
        for ds, o in r["on"].items():
            # replies that could not be read count as wrong without being overrides
            o["unread"] = o["right"] + o["fixed"] - o["broke"] - round(o["acc"] * o["n"] / 100)
            if not 0 <= o["unread"] <= .01 * o["n"]:
                sys.exit(f"{r['name']} on {ds}: fixed and broken verdicts do not add up to the final accuracy")
    off = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
    if off:
        sys.exit(f"these no longer match the write-up (got, reported): {off}")


def main() -> None:
    need = [*JUDGES, "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "S1", "S2", "S3", "S4"]
    with ProcessPoolExecutor(8) as pool:
        runs = dict(zip(need, pool.map(load, need)))
    judges = [{"id": j, "name": name, "served": served, "acc": {ds: [pct(r["accuracy"]), r["n_items"]] for ds in DATASETS
               if (r := runs[j]["table"].get((ds, "nocue", "judge", "none")))},
               "cells": {f"{ds}|{c}": cell(runs[j], ds, c) for ds in DATASETS if ds in runs[j]["profiles"] for c in CUES}}
              for j, (name, served) in JUDGES.items()]
    biased = [(j["id"], *k.split("|")) for j in judges for k, c in j["cells"].items() if c["det"]]
    back = [runs["R9"]["table"]["llmbar", c, "meta", "none"] for c in ("position", "recency")]
    data = {"judges": judges, "biased": len(biased), "conditions": sum(len(j["cells"]) for j in judges), "all": summarize(runs, biased),
            "reviewers": reviewers(runs), "luna": luna(runs), "haiku_on_sonnet": pct(mean(r["meta_gain"] for r in back)),
            "haiku": {"acc": pct(mean(runs["J1"]["table"]["llmbar", c, "judge", "none"]["accuracy"] for c in ("position", "recency"))),
                      "pull": pct(mean(abs(runs["J1"]["table"]["llmbar", c, "judge", "none"]["cue_pull"]) for c in ("position", "recency")))},
            "runs": [[k, what, bench, folder] for k, what, bench, folder in re.findall(r"^\| (\w+′?) \| (.+?) \| (.+?) \| `([^`]+)` \|$", INDEX, re.M)]}
    check(data)
    page = (ROOT / "scripts" / "results_page_template.html").read_text(encoding="utf-8")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (ROOT / "docs" / "index.html").write_text(page.replace("__DATA__", blob), encoding="utf-8")
    print(f"docs/index.html written, {len(blob) // 1024} KB of data, headline numbers match the write-up")


if __name__ == "__main__":
    main()
