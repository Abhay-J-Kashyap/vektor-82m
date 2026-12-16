import json
from pathlib import Path

import pytest

from embedder.release import push, render_model_card

FACTS = json.loads((Path(__file__).parent / "fixtures" / "release_facts.json").read_text())
REQUIRED = ["## Architecture", "## Training data", "## Compute", "## Results", "## Limitations", "## How to use"]


KINDS = ["encoder", "embedding", "baseline_ettin68m", "baseline_distilroberta"]


@pytest.mark.parametrize("kind", KINDS)
def test_cards_complete(kind):
    card = render_model_card(kind, FACTS)
    assert all(h in card for h in REQUIRED) and "{{" not in card and "TODO" not in card
    assert card.startswith("---\n") and "license: apache-2.0" in card
    assert "·" in card and "Â" not in card  # the template is UTF-8, also on Windows


@pytest.mark.parametrize("kind,title,hub_id,dims,hours", [
    ("baseline_ettin68m", "Vektor baseline: Ettin-encoder-68m", "jhu-clsp/ettin-encoder-68m", "512/256/128/64", "0.76 L40S-hours"),
    ("baseline_distilroberta", "Vektor baseline: DistilRoBERTa-base", "distilbert/distilroberta-base", "768/256/128/64", "0.54 L40S-hours"),
])
def test_baseline_cards_credit_the_base_model_and_never_claim_scratch(kind, title, hub_id, dims, hours):
    card = render_model_card(kind, FACTS)
    assert title in card and hub_id in card and dims in card and hours in card
    assert FACTS[f"{kind}_repo"] in card and "from scratch" not in card.lower()
    assert "ModernBERT-base" not in card


def test_embedding_card_shows_usage_with_prompts():
    card = render_model_card("embedding", FACTS)
    assert 'prompt_name="query"' in card and FACTS["embedding_repo"] in card and "4.4 H100-hours" in card


def test_embedding_card_links_both_baselines_and_not_modernbert_base():
    card = render_model_card("embedding", FACTS)
    assert FACTS["baseline_ettin68m_repo"] in card and FACTS["baseline_distilroberta_repo"] in card
    assert "ModernBERT-base" not in card


def test_embedding_card_links_original_baselines_when_they_are_not_published():
    facts = {k: v for k, v in FACTS.items() if not k.startswith("baseline_")}
    card = render_model_card("embedding", facts)
    assert "https://huggingface.co/jhu-clsp/ettin-encoder-68m" in card
    assert "https://huggingface.co/distilbert/distilroberta-base" in card and "vektor-baseline" not in card


def test_release_publishes_only_the_kinds_listed(tmp_path):
    from embedder.config import load_config
    from embedder.release import release_from_config

    results = tmp_path / "results"
    (results / "own").mkdir(parents=True)
    (results / "README_table.md").write_text(FACTS["results_table"])
    (results / "own" / "memory.json").write_text(json.dumps({"recall@5": 0.7, "recall@10": 0.8, "ndcg@10": 0.55}))
    emb = tmp_path / "embedding"
    emb.mkdir()
    cfg = load_config("configs/release.yaml")
    cfg.update(results_dir=str(results), publish=["embedding"], dirs={"embedding": str(emb)},
               facts={k: v for k, v in FACTS.items() if not k.endswith("_repo") and k not in ("results_table", "memory_table")})
    pushed = []

    class FakeApi:
        def create_repo(self, repo_id, private, exist_ok):
            pushed.append(repo_id)

        def upload_folder(self, folder_path, repo_id, commit_message):
            pass

    release_from_config(cfg, api=FakeApi())
    assert pushed == ["Abhay2310/vektor-82m"]
    assert "vektor-baseline" not in (emb / "README.md").read_text(encoding="utf-8")


def test_release_uses_a_hand_written_card_when_configured(tmp_path):
    from embedder.config import load_config
    from embedder.release import release_from_config

    results = tmp_path / "results"
    results.mkdir()
    (results / "README_table.md").write_text(FACTS["results_table"])
    emb, card = tmp_path / "embedding", tmp_path / "card.md"
    emb.mkdir()
    card.write_text("---\nlicense: apache-2.0\n---\n# My own card · ✓\n", encoding="utf-8")
    cfg = load_config("configs/release.yaml")
    cfg.update(results_dir=str(results), publish=["embedding"], dirs={"embedding": str(emb)},
               card_files={"embedding": str(card)})

    class FakeApi:
        def create_repo(self, repo_id, private, exist_ok):
            pass

        def upload_folder(self, folder_path, repo_id, commit_message):
            pass

    release_from_config(cfg, api=FakeApi())
    assert (emb / "README.md").read_text(encoding="utf-8") == card.read_text(encoding="utf-8")


def test_release_config_points_at_the_hand_written_vektor_card():
    from embedder.config import load_config

    cfg = load_config("configs/release.yaml")
    text = Path(cfg["card_files"]["embedding"]).read_text(encoding="utf-8")
    assert text.startswith("---\n") and "12-task English MTEB subset" in text and "Recall-all@k" in text


def test_unset_wandb_url_is_not_printed_as_none():
    card = render_model_card("embedding", dict(FACTS, wandb_url=None))
    assert "Training logs: not published" in card and "None" not in card


def test_missing_fact_raises():
    facts = dict(FACTS)
    del facts["pretrain_gpu_hours"]
    with pytest.raises(KeyError, match="pretrain_gpu_hours"):
        render_model_card("embedding", facts)


def test_display_names_relabel_and_order_card_tables(tmp_path):
    from embedder.release import memory_table, relabel_rows

    names = {"own": "vektor-82m (ours)", "base": "Baseline X"}
    t = relabel_rows("| model | overall |\n|---|---|\n| own | 0.60 |\n| other | 0.50 |", names)
    assert "| vektor-82m (ours) | 0.60 |" in t and "| other | 0.50 |" in t and "| own |" not in t
    for d in ("base", "own", "zzz"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "memory.json").write_text(json.dumps({"recall@5": 0.5, "recall@10": 0.6, "ndcg@10": 0.4}))
    rows = [line.split(" | ")[0] for line in memory_table(tmp_path, names).splitlines()[2:]]
    assert rows == ["| vektor-82m (ours)", "| Baseline X", "| zzz"]  # display_names order first, then the rest


def test_memory_table_labels_recall_any_and_all(tmp_path):
    from embedder.release import memory_table

    (tmp_path / "new").mkdir()
    (tmp_path / "new" / "memory.json").write_text(json.dumps(
        {"recall_any@5": 0.96, "recall_all@5": 0.81, "recall_any@10": 0.98, "recall_all@10": 0.9, "ndcg@10": 0.87}))
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "memory.json").write_text(json.dumps({"recall@5": 0.9, "recall@10": 0.95, "ndcg@10": 0.8}))
    t = memory_table(tmp_path)
    assert "recall-any@5 | recall-all@5" in t.splitlines()[0]
    assert "| new | 0.960 | 0.810 | 0.980 | 0.900 | 0.870 |" in t and "| old | 0.900 | n/a | 0.950 | n/a | 0.800 |" in t


def test_push_writes_readme_and_uploads(tmp_path):
    calls = {}

    class FakeApi:
        def create_repo(self, repo_id, private, exist_ok):
            calls["create"] = (repo_id, private, exist_ok)

        def upload_folder(self, folder_path, repo_id, commit_message):
            calls["upload"] = (folder_path, repo_id)

    url = push(tmp_path, "me/model", "# card", private=True, api=FakeApi())
    assert (tmp_path / "README.md").read_text() == "# card"
    assert calls["create"] == ("me/model", True, True) and calls["upload"] == (str(tmp_path), "me/model")
    assert url == "https://huggingface.co/me/model"


def test_release_from_config_pushes_four_models(tmp_path):
    from embedder.config import load_config
    from embedder.release import release_from_config

    results = tmp_path / "results"
    (results / "own").mkdir(parents=True)
    (results / "README_table.md").write_text(FACTS["results_table"])
    (results / "own" / "memory.json").write_text(json.dumps({"recall@5": 0.7, "recall@10": 0.8, "ndcg@10": 0.55}))
    (results / "costs.csv").write_text("run_id,gpu,seconds,usd,status,utc_timestamp\nr1,H100,100,10.5,ok,x\nr2,L40S,10,2.0,ok,x\n")
    dirs = {k: tmp_path / k for k in KINDS}
    for d in dirs.values():
        d.mkdir()
    cfg = load_config("configs/release.yaml")
    cfg["hf_namespace"] = "me"
    cfg["publish"] = None  # no list: every kind
    cfg["results_dir"], cfg["costs_csv"] = str(results), str(results / "costs.csv")
    cfg["dirs"] = {k: str(v) for k, v in dirs.items()}
    cfg["facts"] = {k: v for k, v in FACTS.items() if not k.endswith("_repo") and k not in (
        "results_table", "memory_table", "total_usd")}
    pushed = []

    class FakeApi:
        def create_repo(self, repo_id, private, exist_ok):
            pushed.append(repo_id)

        def upload_folder(self, folder_path, repo_id, commit_message):
            pass

    urls = release_from_config(cfg, api=FakeApi())
    assert pushed == ["me/vektor-82m-encoder", "me/vektor-82m", "me/vektor-baseline-ettin68m",
                      "me/vektor-baseline-distilroberta"]
    card = (dirs["embedding"] / "README.md").read_text(encoding="utf-8")


def test_release_requires_namespace():
    from embedder.config import load_config
    from embedder.release import release_from_config

    cfg = load_config("configs/release.yaml") | {"hf_namespace": None}
    with pytest.raises(ValueError, match="hf_namespace"):
        release_from_config(cfg)
