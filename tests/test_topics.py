import numpy as np

from scripts.classify_topics import classify_from_scores, lexicon_raw_scores
from scripts.taxonomy import GROUPS, GROUP_LEAVES, LEAVES, LEAF_BY_ID


def test_taxonomy_integrity():
    assert len(GROUPS) == 12
    assert len(LEAVES) == 74
    ids = [l["id"] for l in LEAVES]
    assert len(set(ids)) == 74
    assert set(LEAF_BY_ID) == set(ids)
    for g in GROUPS:
        assert GROUP_LEAVES[g["id"]]
        for lid in GROUP_LEAVES[g["id"]]:
            leaf = LEAF_BY_ID[lid] if isinstance(lid, str) else lid
            assert leaf["g"] == g["id"]
    for l in LEAVES:
        assert 0.3 <= l["cut"] <= 0.9 and l["pats"] and l["ex"]


def test_lexicon_and_selection_primary():
    sims = np.full(len(LEAVES), 0.42, dtype=np.float32)
    # Strong match on LoRA / parameter-efficient fine-tuning
    title = "LoRA: Low-Rank Adaptation of Large Language Models"
    abs_txt = "We propose low-rank adaptation (LoRA) which freezes pre-trained model weights and injects trainable rank decomposition matrices."
    lex = lexicon_raw_scores(title, abs_txt)
    lora_idx = next(i for i, l in enumerate(LEAVES) if l["id"] == "llm-eff")
    sims[lora_idx] = 0.68
    f = classify_from_scores(sims, lex)
    assert f and f[0] == "llm-eff"
    assert 1 <= len(f) <= 4


def test_no_flood_of_sibling_tags():
    sims = np.full(len(LEAVES), 0.40, dtype=np.float32)
    # Boost 5 sibling leaves within llm group above cut
    for l in [x for x in LEAVES if x["g"] == "llm"][:5]:
        idx = next(i for i, x in enumerate(LEAVES) if x["id"] == l["id"])
        sims[idx] = 0.66
    f = classify_from_scores(sims, np.zeros(len(LEAVES), dtype=np.float32))
    llm_count = sum(1 for x in f if LEAF_BY_ID[x]["g"] == "llm")
    assert llm_count <= 2
