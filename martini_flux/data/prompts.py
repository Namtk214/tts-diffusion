"""Prompt collection, tagging, family grouping and family-level train/val/test split.

Splits are made by *prompt family* (near-duplicate / same-template prompts share
a family) so that paraphrases never straddle train and test.  Once written, the
split files are hash-locked in ``splits_manifest.json``; loaders verify the hash.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

from ..utils import read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl

SPLITS = ("train", "val", "test")

_NUM_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
              "ten", "eleven", "twelve", "a couple", "several", "dozen"}
_COLOR_WORDS = {"red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black",
                "white", "gray", "grey", "cyan", "magenta", "violet", "gold", "golden", "silver",
                "beige", "teal", "turquoise", "maroon", "navy"}
_SPATIAL = ("left of", "right of", "above", "below", "on top of", "under", "beneath",
            "behind", "in front of", "next to", "beside", "between", "inside", "near")
_STYLE = ("painting", "style", "watercolor", "oil", "sketch", "illustration", "anime",
          "cartoon", "render", "cinematic", "photorealistic", "digital art", "pixel art",
          "impressionist", "surreal", "concept art", "3d", "vintage", "ukiyo-e")
_TEXT_PAT = re.compile(r"(\"[^\"]+\"|'[^']+'|\bsays\b|\bsaying\b|\bwritten\b|\btext\b|"
                       r"\bsign\b|\blettering\b|\bword\b|\blogo\b)", re.I)
_ARTICLES = {"a", "an", "the"}
TAGS = ("object", "counting", "spatial", "color", "text", "style", "complex")
_GENEVAL_TAG_MAP = {"single_object": "object", "two_object": "object", "counting": "counting",
                    "colors": "color", "position": "spatial", "color_attr": "color"}


def prompt_id_for(text: str) -> str:
    return "p_" + sha256_text(text.strip())[:12]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def tag_prompt(text: str, given_tags: Iterable[str] = ()) -> list[str]:
    tags = set()
    for t in given_tags:
        tags.add(_GENEVAL_TAG_MAP.get(t, t))
    low = " " + text.lower() + " "
    toks = _tokens(text)
    if any(w in toks for w in _NUM_WORDS) or re.search(r"\b\d+\b", low):
        tags.add("counting")
    if any(w in toks for w in _COLOR_WORDS):
        tags.add("color")
    if any(f" {s} " in low for s in _SPATIAL):
        tags.add("spatial")
    if any(s in low for s in _STYLE):
        tags.add("style")
    if _TEXT_PAT.search(text):
        tags.add("text")
    if len(toks) >= 25 or text.count(",") >= 4:
        tags.add("complex")
    if not tags or tags <= {"color", "counting"}:
        tags.add("object")
    return sorted(t for t in tags if t in TAGS) or ["object"]


def primary_tag(tags: list[str]) -> str:
    order = ("text", "spatial", "counting", "color", "complex", "style", "object")
    for t in order:
        if t in tags:
            return t
    return "object"


def template_key(text: str) -> str:
    """Canonical template: numbers/colors abstracted, articles and punctuation dropped."""
    out = []
    for tok in _tokens(text):
        if tok in _ARTICLES:
            continue
        if tok.isdigit() or tok in _NUM_WORDS:
            out.append("<num>")
        elif tok in _COLOR_WORDS:
            out.append("<color>")
        else:
            out.append(tok.rstrip("s") if len(tok) > 3 else tok)  # crude plural folding
    return " ".join(out)


class _UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def assign_families(texts: list[str], jaccard_threshold: float = 0.8) -> list[str]:
    """Union prompts with identical template key or token-set Jaccard >= threshold."""
    n = len(texts)
    uf = _UnionFind(n)
    keys = [template_key(t) for t in texts]
    by_key: dict[str, int] = {}
    for i, k in enumerate(keys):
        if k in by_key:
            uf.union(i, by_key[k])
        else:
            by_key[k] = i
    sets = [frozenset(k.split()) for k in keys]
    # inverted index on rare-ish tokens to avoid a full O(n^2) scan
    df = Counter(tok for s in sets for tok in s)
    index: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(sets):
        for tok in s:
            if df[tok] <= max(50, n // 20):
                index[tok].append(i)
    for i, s in enumerate(sets):
        if not s:
            continue
        cands = set()
        for tok in s:
            cands.update(j for j in index.get(tok, ()) if j > i)
        for j in cands:
            inter = len(s & sets[j])
            if inter and inter / len(s | sets[j]) >= jaccard_threshold:
                uf.union(i, j)
    roots = [uf.find(i) for i in range(n)]
    return ["f_" + sha256_text(texts[r])[:10] for r in roots]


def load_raw_prompts(paths: Iterable[str | Path]) -> list[dict]:
    """Accept .txt (one prompt per line, '#' comments) or .jsonl with a 'prompt' field
    (GenEval metadata: 'tag' is used as a given tag)."""
    rows: list[dict] = []
    seen: set[str] = set()
    for p in paths:
        p = Path(p)
        if p.suffix == ".jsonl":
            for r in read_jsonl(p):
                text = str(r.get("prompt", r.get("text", ""))).strip()
                given = r.get("tags") or ([r["tag"]] if "tag" in r else [])
                if text and text not in seen:
                    seen.add(text)
                    rows.append({"prompt": text, "source": p.stem, "given_tags": list(given),
                                 "metadata": {k: v for k, v in r.items()
                                              if k not in ("prompt", "text")}})
        else:
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    text = line.strip()
                    if text and not text.startswith("#") and text not in seen:
                        seen.add(text)
                        rows.append({"prompt": text, "source": p.stem, "given_tags": [],
                                     "metadata": {}})
    return rows


def build_prompt_table(raw: list[dict], jaccard_threshold: float = 0.8) -> list[dict]:
    texts = [r["prompt"] for r in raw]
    fams = assign_families(texts, jaccard_threshold)
    out = []
    for r, fam in zip(raw, fams):
        tags = tag_prompt(r["prompt"], r.get("given_tags", ()))
        out.append({"prompt_id": prompt_id_for(r["prompt"]), "prompt": r["prompt"],
                    "source": r.get("source", ""), "tags": tags, "primary_tag": primary_tag(tags),
                    "family_id": fam, "n_words": len(_tokens(r["prompt"])),
                    "metadata": r.get("metadata", {})})
    return out


def split_by_family(rows: list[dict], n_train: int, n_val: int, n_test: int,
                    seed: int) -> dict[str, list[dict]]:
    """Family-level split, approximately stratified by the family's primary tag.

    Families are never split.  If more prompts are available than requested the
    surplus families are dropped (deterministically, given `seed`)."""
    rng = np.random.default_rng(seed)
    targets = {"train": n_train, "val": n_val, "test": n_test}
    total = sum(targets.values())
    fam_rows: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        fam_rows[r["family_id"]].append(r)
    fam_tag = {f: Counter(primary_tag(x["tags"]) for x in rs).most_common(1)[0][0]
               for f, rs in fam_rows.items()}
    fams = list(fam_rows)
    rng.shuffle(fams)
    # interleave tags so every split sees every tag early (stratification)
    by_tag: dict[str, list[str]] = defaultdict(list)
    for f in fams:
        by_tag[fam_tag[f]].append(f)
    order: list[str] = []
    tag_lists = [by_tag[t] for t in sorted(by_tag)]
    ptr = [0] * len(tag_lists)
    sizes = np.array([len(x) for x in tag_lists], dtype=float)
    while len(order) < len(fams):
        frac = np.array([ptr[i] / sizes[i] if sizes[i] else 1.0 for i in range(len(tag_lists))])
        i = int(np.argmin(frac))
        order.append(tag_lists[i][ptr[i]])
        ptr[i] += 1

    counts = {s: 0 for s in SPLITS}
    out: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for f in order:
        if sum(counts.values()) >= total:
            break
        size = len(fam_rows[f])
        deficits = {s: (targets[s] - counts[s]) / max(targets[s], 1) for s in SPLITS
                    if counts[s] + size <= targets[s]}
        if not deficits:
            continue
        s = max(deficits, key=deficits.get)
        for r in fam_rows[f]:
            out[s].append(dict(r, split=s))
        counts[s] += size
    for s in SPLITS:
        out[s].sort(key=lambda r: r["prompt_id"])
    _assert_disjoint_families(out)
    return out


def _assert_disjoint_families(splits: dict[str, list[dict]]) -> None:
    fam_sets = {s: {r["family_id"] for r in rs} for s, rs in splits.items()}
    for a in SPLITS:
        for b in SPLITS:
            if a < b and fam_sets[a] & fam_sets[b]:
                raise AssertionError(f"family leakage between {a} and {b}")
    ids = [r["prompt_id"] for rs in splits.values() for r in rs]
    if len(ids) != len(set(ids)):
        raise AssertionError("duplicate prompt_id across splits")


def write_locked_splits(splits: dict[str, list[dict]], data_dir: str | Path,
                        force: bool = False, extra: dict | None = None) -> dict:
    data_dir = Path(data_dir)
    manifest_path = data_dir / "splits_manifest.json"
    if manifest_path.exists() and not force:
        raise FileExistsError(f"{manifest_path} exists: splits are locked. Use --force to rebuild "
                              f"(only before any scoring / evaluation!).")
    manifest = {"files": {}, "counts": {}, "extra": extra or {}}
    for s in SPLITS:
        path = data_dir / f"prompts_{s}.jsonl"
        write_jsonl(path, splits[s])
        manifest["files"][s] = {"path": path.name, "sha256": sha256_file(path)}
        manifest["counts"][s] = len(splits[s])
        manifest["counts"][f"{s}_families"] = len({r["family_id"] for r in splits[s]})
        manifest["counts"][f"{s}_tags"] = dict(Counter(r["primary_tag"] for r in splits[s]))
    write_json(manifest_path, manifest)
    return manifest


def load_split(data_dir: str | Path, split: str, verify: bool = True) -> list[dict]:
    data_dir = Path(data_dir)
    path = data_dir / f"prompts_{split}.jsonl"
    if verify:
        manifest = read_json(data_dir / "splits_manifest.json")
        expected = manifest["files"][split]["sha256"]
        if sha256_file(path) != expected:
            raise RuntimeError(f"{path} does not match locked hash; splits were modified after lock")
    return read_jsonl(path)


def load_all_splits(data_dir: str | Path, verify: bool = True) -> dict[str, list[dict]]:
    return {s: load_split(data_dir, s, verify) for s in SPLITS}


def prompt_lookup(data_dir: str | Path) -> dict[str, dict]:
    return {r["prompt_id"]: r for rs in load_all_splits(data_dir).values() for r in rs}
