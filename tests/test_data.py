import numpy as np
import pandas as pd
import pytest

from martini_flux import SCORE_COLUMNS
from martini_flux.data import cache as C
from martini_flux.data.feedback import (gumbel_rankings, plan_fit_labels, preference_groups, preference_subset,
                                        value_order, value_subset)
from martini_flux.data.normalization import OracleNormalizer, ScoreNormalizer
from martini_flux.data.prompts import (assign_families, build_prompt_table, load_split, split_by_family,
                                       tag_prompt, write_locked_splits)


def synth_prompts(n=300):
    objs = ["dog", "cat", "car", "tree", "house", "boat", "bird", "chair", "lamp", "clock"]
    rows = []
    for i in range(n):
        o = objs[i % len(objs)]
        if i % 3 == 0:
            text = f"a photo of {['two', 'three', 'four'][i % 3]} {o}s number {i}"
        elif i % 3 == 1:
            text = f"an oil painting of a {o} near a lake, variant {i}"
        else:
            text = f"a red {o} to the left of a blue {objs[(i + 1) % 10]} id{i}"
        rows.append({"prompt": text, "source": "synth", "given_tags": []})
    return rows


def test_tags():
    assert "counting" in tag_prompt("a photo of three dogs")
    assert "spatial" in tag_prompt("a cat to the left of a dog")
    assert "text" in tag_prompt('a sign that says "hello"')
    assert "style" in tag_prompt("an oil painting of a boat")


def test_families_group_color_and_number_variants():
    fam = assign_families(["a photo of a red car", "a photo of the blue car", "a photo of two cars",
                           "a photo of 3 car", "an astronaut riding a horse on the moon"])
    assert fam[0] == fam[1] and fam[2] == fam[3] and fam[0] != fam[4] and fam[2] != fam[4]


def test_split_by_family_no_leakage_and_lock(tmp_path):
    table = build_prompt_table(synth_prompts(), 0.8)
    splits = split_by_family(table, 150, 40, 40, seed=0)
    assert sum(len(v) for v in splits.values()) <= 230
    fams = {s: {r["family_id"] for r in rs} for s, rs in splits.items()}
    assert not (fams["train"] & fams["test"]) and not (fams["val"] & fams["test"])
    write_locked_splits(splits, tmp_path)
    assert len(load_split(tmp_path, "train")) == len(splits["train"])
    with pytest.raises(FileExistsError):
        write_locked_splits(splits, tmp_path)
    p = tmp_path / "prompts_test.jsonl"
    p.write_text(p.read_text() + '{"prompt_id": "x"}\n')
    with pytest.raises(RuntimeError):
        load_split(tmp_path, "test")


def pool(n_prompts=50, per=16):
    rows = []
    for p in range(n_prompts):
        for s in range(per):
            rows.append({"image_id": f"p{p:03d}__s{s:06d}", "prompt_id": f"p{p:03d}"})
    return pd.DataFrame(rows)


def test_nested_value_budgets():
    df = pool()
    vo = value_order(df, 4, seed=0, max_budget=512)
    a, sa = value_subset(vo, 128)
    b, sb = value_subset(vo, 512)
    assert set(a["image_id"]) <= set(b["image_id"])
    assert sa.n_unique_images == 128 and sa.n_prompts == 32       # 4 images on 32 prompts
    assert sb.n_prompts == 50


def test_preference_budget_accounting_and_rankings():
    df = pool()
    groups = preference_groups(df, 8, seed=0, max_budget=512)
    assert all(len(set(g)) == 8 for g in groups["image_ids"])
    oz = {i: float(np.random.default_rng(hash(i) % 2**32).normal()) for i in df["image_id"]}
    rk = gumbel_rankings(groups, oz, 0.5, rankings_per_group=2, seed=0)
    rk2 = gumbel_rankings(groups, oz, 0.5, rankings_per_group=2, seed=0)
    assert rk["ranked_image_ids"].tolist() == rk2["ranked_image_ids"].tolist()
    sub, st = preference_subset(rk, 256, 8)
    assert st.n_unique_images == 256 and st.n_queries == 64 and abs(st.reuse_factor - 2.0) < 1e-9
    # all images in one ranking share a prompt
    pid_of = dict(zip(df["image_id"], df["prompt_id"]))
    assert all(len({pid_of[i] for i in r}) == 1 for r in rk["ranked_image_ids"])


def test_fit_label_plan_covers_both_regimes():
    df = pool()
    plan = plan_fit_labels(df, [128, 512], 4, 8, seed=0)
    vo = value_order(df, 4, 0, 512)
    gr = preference_groups(df, 8, 0, 512)
    need = set(vo["image_id"]) | {i for g in gr["image_ids"] for i in g}
    assert set(plan["image_id"]) == need
    with pytest.raises(ValueError):
        plan_fit_labels(df, [10_000], 4, 8, seed=0)


def test_normalizers():
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(100, 4)) * [1, 2, 3, 4] + [1, 2, 3, 4],
                      columns=list(SCORE_COLUMNS))
    sn = ScoreNormalizer.fit(df)
    z = sn.transform(df[list(SCORE_COLUMNS)].to_numpy())
    assert np.allclose(z.mean(0), 0, atol=1e-9) and np.allclose(z.std(0, ddof=1), 1)
    on = OracleNormalizer.fit(np.array([1.0, 2.0, 3.0]))
    assert np.allclose(on.inverse(on.z([1.5])), [1.5])


def test_training_label_leakage_guard(tmp_path):
    split = {"a": "train", "b": "val", "c": "test"}
    C.write_oracle_labels(tmp_path, "fit", pd.DataFrame({"image_id": ["a1"], "prompt_id": ["a"],
                                                         "oracle_score": [1.0], "oracle_hash": ["h"]}))
    C.write_oracle_labels(tmp_path, "val", pd.DataFrame({"image_id": ["b1"], "prompt_id": ["b"],
                                                         "oracle_score": [1.0], "oracle_hash": ["h"]}))
    C.write_oracle_labels(tmp_path, "eval", pd.DataFrame({"image_id": ["c1"], "prompt_id": ["c"],
                                                          "oracle_score": [9.0], "oracle_hash": ["h"]}))
    lab = C.load_training_labels(tmp_path, split)
    assert set(lab["image_id"]) == {"a1", "b1"}                       # eval labels never returned
    C.write_oracle_labels(tmp_path, "fit", pd.DataFrame({"image_id": ["c2"], "prompt_id": ["c"],
                                                         "oracle_score": [1.0], "oracle_hash": ["h"]}))
    with pytest.raises(RuntimeError):
        C.load_training_labels(tmp_path, split)
