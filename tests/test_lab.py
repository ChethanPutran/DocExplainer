"""The lab (D09): a paper's model as a checked spec, a graph built from it in Modelwright, the reader's idea as a variant, experiments.

The language model is scripted and Modelwright is a fake (or httpx's mock transport for the HTTP adapter): no network, no real model.
"""
import copy
import json

import httpx
import pytest

from doc_explainer.core.lab import LabError, LabService, Passage, SqliteLabStore, clean_spec
from doc_explainer.core.lab import draft, spec as specs
from doc_explainer.orchestrator.modelwright import HttpModelStudio, is_local

from fakes import Brain

PAPER = """# Tiny ConvNet

## Abstract

We propose a tiny convolutional network for the classification of handwritten digits.

## Model

The network applies a 3x3 convolution with 32 filters followed by ReLU. A linear layer maps the pooled features to 10 classes.

## Training

We train with Adam at a learning rate of 0.001 for 5 epochs.

## Results

The model reaches 98.1% accuracy on MNIST.

## References

[1] A. Person. Older nets. In that work we train with SGD at a learning rate of 0.1 and momentum.
"""

PASSAGES = [Passage(1, "Abstract", "We propose a tiny convolutional network for the classification of handwritten digits."),
            Passage(2, "Model", "The network applies a 3x3 convolution with 32 filters followed by ReLU. A linear layer maps the pooled "
                                "features to 10 classes."),
            Passage(3, "Training", "We train with Adam at a learning rate of 0.001 for 5 epochs."),
            Passage(3, "Results", "The model reaches 98.1% accuracy on MNIST.")]


def spec_answer():
    return {
        "title": "Tiny ConvNet", "summary": "A small CNN for digits.", "task": {"modality": "Image", "kind": "classification"},
        "inputs": [{"name": "x", "shape": "[B, 1, 28, 28]", "dtype": "float32", "source": {"page": 9, "quote": ""}}],
        "outputs": [{"name": "logits", "shape": "[B, 10]", "source": {"page": 2, "quote": "maps the pooled features to 10 classes"}}],
        "blocks": [
            {"id": "conv", "name": "Convolution", "kind": "convolution", "params": {"filters": 32, "kernel": "3x3"},
             "source": {"page": 1, "quote": "applies a 3x3 convolution with 32 filters followed by ReLU"}},
            {"id": "head", "name": "Classifier", "kind": "mlp", "after": ["conv", "nowhere"], "params": {"out": 10},
             "source": {"page": 2, "quote": "A linear layer maps the pooled features to 10 classes."}},
        ],
        "training": [
            {"name": "optimizer", "value": "Adam, lr 0.001", "source": {"page": 3, "quote": "We train with Adam at a learning rate of 0.001"}},
            {"name": "batch size", "value": "64", "source": {"page": 3, "quote": "a batch size of 64 is used throughout training"}},
            {"name": "old optimizer", "value": "SGD", "source": {"page": 4, "quote": "we train with SGD at a learning rate of 0.1"}},
            {"name": "epochs", "value": "5", "source": {"page": 3, "quote": "Adam"}},
        ],
        "datasets": [{"name": "MNIST", "value": "evaluation", "source": {"quote": "accuracy on MNIST"}}],
        "results": [{"metric": "accuracy", "value": "98.1", "dataset": "MNIST", "model": "Tiny ConvNet",
                     "source": {"page": 3, "quote": "The model reaches 98.1% accuracy on MNIST."}}],
        "open_questions": ["Which pooling?"],
    }


def package(out_features=10, extra_node=None):
    nodes = [{"id": "conv", "op": "core.nn.Conv2d@1", "params": {"in_channels": 1, "out_channels": 32, "kernel_size": 3}, "x-block": "conv"},
             {"id": "head", "op": "core.nn.Linear@1", "params": {"in_features": 32, "out_features": out_features}, "x-block": "head"}]
    if extra_node:
        nodes.append(extra_node)
    return {"name": "anything", "id": "mg_from_the_model",
            "definitions": {"Model": {"inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 1, 28, 28]}}],
                                      "outputs": [{"name": "logits"}], "nodes": nodes,
                                      "edges": [{"src": "$in:x", "dst": "conv:x"}, {"src": "conv:out", "dst": "head:x"},
                                                {"src": "head:out", "dst": "$out:logits"}]}}}


COMPONENTS = [
    {"id": "core.nn.Linear@1", "label": "Linear", "category": "mlp", "summary": "Fully connected layer", "inputs": [{"name": "x", "shape": "[..., in]"}],
     "outputs": [{"name": "out"}], "params_schema": {"required": ["in_features", "out_features"], "x-order": ["in_features", "out_features", "bias"],
     "properties": {"in_features": {"x-kind": "int"}, "out_features": {"x-kind": "int"}, "bias": {"x-kind": "bool", "default": True}}}},
    {"id": "core.nn.Conv2d@1", "label": "Conv2d", "category": "cnn", "summary": "2D convolution", "inputs": [{"name": "x", "shape": "[B, C, H, W]"}],
     "outputs": [{"name": "out"}], "params_schema": {"required": ["in_channels"], "properties": {"in_channels": {"type": "integer"}}}},
    {"id": "core.external.Module@1", "label": "External", "category": "external"},
    {"id": "core.soon.Thing@1", "label": "Not yet", "category": "mlp", "available": False},
]


class LabLLM(Brain):
    """Answers the lab's prompts from a script, and everything else as the usual scripted model."""

    def __init__(self, packages=None, spec=None):
        super().__init__()
        self.spec, self.packages, self.lab = spec or spec_answer(), list(packages or [package()]), []

    def ask_json(self, system, user):
        if system == specs.SYSTEM:
            self.lab.append(("spec", user))
            return copy.deepcopy(self.spec)
        if system == draft.SYSTEM:
            self.lab.append(("draft", user))
            pkg = self.packages.pop(0) if len(self.packages) > 1 else self.packages[0]
            return {"package": copy.deepcopy(pkg), "notes": ["chose a kernel size"], "changes": ["added dropout"], "cannot_build": []}
        return super().ask_json(system, user)


class FakeStudio:
    """Like Modelwright, a graph belongs to the project it was made in; ``within`` shares everything but the project."""
    project = "default"

    def __init__(self, invalid=0, experiments=True, roles=None):
        self.invalid, self.experiments_ok = invalid, experiments
        self.validated, self.graphs, self.started = [], {}, []
        self.graph_project, self.started_in, self.asked = {}, [], []
        self.roles = roles if roles is not None else {"default": "developer", "p_ssm": "admin", "p_look": "viewer"}

    def within(self, project):
        view = copy.copy(self)
        view.project = project
        return view

    def projects(self):
        may = ("developer", "maintainer", "admin")
        return [{"id": p, "name": p.upper(), "role": r, "can_build": r in may, "can_train": r in may} for p, r in self.roles.items()]

    def status(self):
        self.asked.append(self.project)
        role = self.roles.get(self.project)
        auth = ({"ok": False, "message": f"Modelwright refused this token for project '{self.project}': No such project"} if role is None else
                {"ok": True, "enabled": True, "project": self.project, "role": role, "can_build": role != "viewer",
                 "can_train": role != "viewer", "message": ""})
        return {"reachable": True, "url": "http://127.0.0.1:8100/api/v1", "message": "ready", "capabilities": {"programs": ["supervised"]},
                "auth": auth}

    def components(self):
        return COMPONENTS

    def validate(self, pkg):
        self.validated.append(copy.deepcopy(pkg))
        if len(self.validated) <= self.invalid:
            return {"valid": False, "diagnostics": [{"code": "E-SHAPE-001", "severity": "error", "node": "head", "message": "in_features is 32, x has 64"},
                                                    {"code": "W-1", "severity": "warning", "message": "only a warning"}]}
        return {"valid": True, "diagnostics": []}

    def create_graph(self, pkg):
        gid = f"mg_{len(self.graphs) + 1}"
        self.graphs[gid] = copy.deepcopy(pkg)
        self.graph_project[gid] = self.project
        return {"id": gid, "revision": "sha256:0"}

    def get_graph(self, gid):
        if self.graph_project.get(gid) != self.project:
            raise LabError("lab_failed", f"The graph {gid} is no longer in Modelwright (it was deleted there).")
        return {"id": gid, "package": copy.deepcopy(self.graphs[gid])}

    def open_url(self, gid):
        return f"http://127.0.0.1:3000/studio/models/{gid}" + ("" if self.project == "default" else f"?project={self.project}")

    def start_experiment(self, body):
        if not self.experiments_ok:
            raise LabError("lab_unsupported", "This Modelwright cannot run experiments yet (POST /experiments). Update Modelwright.")
        self.started.append(body)
        self.started_in.append(self.project)
        return {"id": "ex_1", "status": "queued"}

    def experiment(self, eid):
        return {"id": eid, "status": "succeeded", "arms": [{"label": "a", "mean": 0.97}]}


class Paper:
    def __init__(self, passages=PASSAGES):
        self.items = passages

    def passages(self, doc_id):
        return list(self.items)


def service(tmp_path, llm=None, studio="fake", rounds=3, paper=None):
    studio = FakeStudio() if studio == "fake" else studio
    lab = LabService(SqliteLabStore(tmp_path / "lab.db"), llm or LabLLM(), paper or Paper(), studio,
                     max_paper_chars=60000, repair_rounds=rounds, clock=lambda: 1000.0)
    return lab, studio


def node(pkg, node_id):
    return next(n for n in pkg["definitions"]["Model"]["nodes"] if n["id"] == node_id)


# ----------------------------------------------------------------------------- the spec
def test_a_quote_must_be_in_the_paper_to_count_as_stated(tmp_path):
    lab, _ = service(tmp_path)
    spec = lab.extract_spec("u", "d")
    blocks = {b["id"]: b for b in spec["blocks"]}
    assert blocks["conv"]["source"] == {"page": 2, "quote": "applies a 3x3 convolution with 32 filters followed by ReLU", "stated": True,
                                        "by_reader": False}                       # the page is where the quote is, not what the model said
    assert blocks["head"]["after"] == ["conv"]                                    # an unknown block is not a predecessor
    training = {f["name"]: f["source"] for f in spec["training"]}
    assert training["optimizer"]["stated"] and training["optimizer"]["page"] == 3
    for invented in ("batch size", "old optimizer", "epochs"):                    # made up, from the references, too short to tell
        assert training[invented] == {"page": None, "quote": "", "stated": False, "by_reader": False}
    assert spec["inputs"][0]["source"]["stated"] is False and spec["task"] == {"modality": "image", "kind": "classification"}
    assert spec["results"][0]["source"]["page"] == 3
    assert any("3 statement(s) could not be found" in q for q in spec["open_questions"])
    assert lab.spec("u", "d") == spec
    with pytest.raises(LabError) as e:
        lab.spec("someone else", "d")
    assert e.value.code == "spec_not_found"


def test_a_long_quote_is_found_by_its_beginning_and_end_and_layout_does_not_matter():
    finder = specs.Finder([Passage(5, "M", "The encoder has six identical layers. Each layer has two sub-layers: multi-head self-attention "
                                         "(Eq. 3) and a position-wise feed-forward network.")])
    assert finder.find("THE ENCODER  has six identical-layers") == 5
    assert finder.find("Each layer has two sub-layers: multi-head self-attention (equation three) and a position-wise feed-forward network.") == 5
    assert finder.find("six layers") is None                                      # too short to be evidence
    assert finder.find("The decoder has six identical layers") is None


def test_a_paper_without_blocks_is_refused_and_one_with_no_text_too(tmp_path):
    lab, _ = service(tmp_path, llm=LabLLM(spec={"title": "x", "blocks": []}))
    with pytest.raises(LabError) as e:
        lab.extract_spec("u", "d")
    assert e.value.code == "processing_failed" and "no layers" in str(e.value)
    lab, _ = service(tmp_path / "empty", paper=Paper([]))
    with pytest.raises(LabError, match="no text"):
        lab.extract_spec("u", "d")


def test_long_papers_send_the_model_and_training_sections_first():
    passages = [Passage(1, "Introduction", "intro " * 300), Passage(2, "Related work", "related " * 300),
                Passage(3, "Model architecture", "model " * 100), Passage(4, "Training details", "training " * 100)]
    chosen = specs.select(passages, 3400)
    assert [p.heading for p in chosen] == ["Introduction", "Model architecture", "Training details"]     # still in reading order
    assert specs.select(passages, 10 ** 6) == passages
    text = specs.prompt(passages, 3400)
    assert "## Model architecture" in text and "[page 3]" in text and "Related work" not in text


def test_clean_spec_keeps_one_shape_whatever_comes_in():
    spec = clean_spec({"blocks": [{"name": "Attention"}, {"name": "Attention"}, "junk", {"id": "x", "repeat": "lots", "params": {"d": [1, 2]}}],
                       "task": "vision", "training": [{"value": "no name"}], "open_questions": "not a list", "unknown": 1})
    assert [b["id"] for b in spec["blocks"]] == ["attention", "attention_2", "x"]
    assert spec["blocks"][2]["repeat"] == 1 and spec["blocks"][2]["params"] == {"d": "1, 2"}
    assert spec["task"] == {"modality": "other", "kind": "other"} and spec["training"] == [] and spec["open_questions"] == []
    assert "unknown" not in spec and spec["blocks"][0]["source"] == {"page": None, "quote": "", "stated": False, "by_reader": False}


def test_what_the_reader_changes_is_theirs_and_cannot_be_passed_off_as_the_papers(tmp_path):
    lab, _ = service(tmp_path)
    spec = lab.extract_spec("u", "d")
    edited = copy.deepcopy(spec)
    edited["training"][1]["value"] = "128"                                        # the batch size the paper does not give
    edited["training"].append({"name": "schedule", "value": "cosine", "source": {"page": 3, "quote": "We train with Adam", "stated": True}})
    edited["blocks"][1]["source"] = {"page": 1, "quote": "invented", "stated": True}   # unchanged content, forged source
    saved = lab.update_spec("u", "d", edited)
    facts = {f["name"]: f for f in saved["training"]}
    assert facts["batch size"]["value"] == "128" and facts["batch size"]["source"] == {"page": None, "quote": "", "stated": False, "by_reader": True}
    assert facts["schedule"]["source"]["by_reader"] and not facts["schedule"]["source"]["stated"]
    assert facts["optimizer"]["source"] == {f["name"]: f for f in spec["training"]}["optimizer"]["source"]
    assert saved["blocks"][1]["source"] == spec["blocks"][1]["source"]           # the checked source comes back, not the forged one
    assert lab.spec("u", "d") == saved


# ----------------------------------------------------------------------------- building the graphs
def test_the_baseline_is_validated_repaired_and_keeps_where_each_node_comes_from(tmp_path):
    llm = LabLLM(packages=[package(out_features=7), package()])
    lab, studio = service(tmp_path, llm=llm, studio=FakeStudio(invalid=1))
    lab.extract_spec("u", "d")
    model = lab.build_model("u", "d", {"title": "Tiny ConvNet", "arxiv_id": "2501.00001"})
    assert (model["role"], model["valid"], model["problems"], model["graph_id"]) == ("baseline", True, [], "mg_1")
    assert model["open_url"] == "http://127.0.0.1:3000/studio/models/mg_1" and "chose a kernel size" in model["changes"]
    kinds = [k for k, _ in llm.lab]
    assert kinds == ["spec", "draft", "draft"]                                    # one repair round was enough
    repair = llm.lab[2][1]
    assert "head: in_features is 32, x has 64" in repair and "only a warning" not in repair
    first = llm.lab[1][1]
    assert "core.nn.Linear@1 (Linear) in: x[..., in]; in_features:int*, out_features:int*, bias:bool=true" in first
    assert "core.external" not in first and "Not yet" not in first and '"programs": ["supervised"]' in first
    assert "applies a 3x3" not in first                                           # quotes stay out of the graph prompt

    saved = studio.graphs["mg_1"]
    assert saved["name"] == "Tiny ConvNet" and "id" not in saved and saved["submodels"] == {"model": {"definition": "Model"}}
    assert saved["x-paper"] == {"source": "doc-explainer", "doc_id": "d", "title": "Tiny ConvNet", "arxiv_id": "2501.00001", "doi": "",
                                "role": "baseline"}
    assert node(saved, "conv")["x-source"] == {"block": "conv", "page": 2, "quote": "applies a 3x3 convolution with 32 filters followed by ReLU",
                                               "stated": True}
    assert "x-block" not in node(saved, "head") and node(saved, "head")["params"]["out_features"] == 10
    assert lab.models("u", "d") == [model] and lab.models("someone else", "d") == []


def test_a_graph_still_wrong_after_the_repair_rounds_is_saved_with_its_problems(tmp_path):
    llm = LabLLM()
    lab, studio = service(tmp_path, llm=llm, studio=FakeStudio(invalid=99), rounds=2)
    lab.extract_spec("u", "d")
    model = lab.build_model("u", "d", {"title": "T"})
    assert model["valid"] is False and model["problems"] == ["head: in_features is 32, x has 64"]
    assert len(studio.validated) == 3 and [k for k, _ in llm.lab].count("draft") == 3 and studio.graphs


def test_the_readers_idea_becomes_a_variant_of_the_papers_model(tmp_path):
    dropout = {"id": "drop", "op": "core.reg.Dropout@1", "params": {"p": 0.1}, "x-block": "idea"}
    variant = package(extra_node=dropout)
    del node(variant, "conv")["x-block"]                                          # the model dropped the block marker of a kept node
    llm = LabLLM(packages=[package()])
    lab, studio = service(tmp_path, llm=llm)
    lab.extract_spec("u", "d")
    base = lab.build_model("u", "d", {"title": "Tiny ConvNet"})
    llm.packages = [variant]
    for wrong in ({"idea": "", "based_on": base["id"]}, {"idea": "x", "based_on": ""}, {"idea": "x", "based_on": "nope"}):
        with pytest.raises(LabError):
            lab.build_model("u", "d", {}, role="variant", **wrong)
    with pytest.raises(LabError) as e:
        lab.build_model("u", "other-doc", {}, role="variant", idea="x", based_on=base["id"])
    assert e.value.code in ("spec_not_found", "lab_model_not_found")
    with pytest.raises(LabError, match="takes no idea"):
        lab.build_model("u", "d", {}, idea="dropout")

    mine = lab.build_model("u", "d", {"title": "Tiny ConvNet"}, role="variant", idea="  add   dropout before the head ", based_on=base["id"])
    assert (mine["role"], mine["idea"], mine["based_on"], mine["name"]) == ("variant", "add dropout before the head", base["id"], "Tiny ConvNet + my idea")
    assert "added dropout" in mine["changes"]
    prompt = llm.lab[-1][1]
    assert "add dropout before the head" in prompt and '"core.nn.Conv2d@1"' in prompt and "x-paper" not in prompt
    saved = studio.graphs[mine["graph_id"]]
    assert saved["x-paper"]["role"] == "variant" and saved["x-paper"]["based_on_graph"] == base["graph_id"]
    assert node(saved, "conv")["x-source"]["block"] == "conv"                     # kept from the paper's model
    assert node(saved, "drop")["x-source"] == {"page": None, "quote": "", "stated": False, "from_idea": True}
    lab.remove_model("u", "d", mine["id"])
    assert [m["id"] for m in lab.models("u", "d")] == [base["id"]] and mine["graph_id"] in studio.graphs   # the graph stays in Modelwright


def test_building_needs_modelwright_and_a_spec(tmp_path):
    lab, _ = service(tmp_path, studio=None)
    assert lab.status()["reachable"] is False and "modelwright.url" in lab.status()["message"]
    lab.extract_spec("u", "d")                                                    # reading the paper does not need Modelwright
    with pytest.raises(LabError) as e:
        lab.build_model("u", "d", {})
    assert e.value.code == "lab_unavailable"
    lab, _ = service(tmp_path / "2")
    with pytest.raises(LabError) as e:
        lab.build_model("u", "d", {})
    assert e.value.code == "spec_not_found"


# ----------------------------------------------------------------------------- experiments
def test_an_experiment_compares_the_models_of_the_paper_with_the_paper_first(tmp_path):
    lab, studio = service(tmp_path, llm=LabLLM(packages=[package()]))
    lab.extract_spec("u", "d")
    base = lab.build_model("u", "d", {"title": "T"})
    idea = lab.build_model("u", "d", {"title": "T"}, role="variant", idea="wider", based_on=base["id"])
    with pytest.raises(LabError):
        lab.start_experiment("u", "d", [idea["id"], idea["id"]], "mnist", [0], "accuracy", {}, 0)
    started = lab.start_experiment("u", "d", [idea["id"], base["id"]], "ds_mnist", [0, 1, 2], "val_accuracy", {"num_epochs": 5}, 7)
    body = studio.started[0]
    assert [a["model_graph"] for a in body["arms"]] == [base["graph_id"], idea["graph_id"]]
    assert (body["seeds"], body["data_seed"], body["base_settings"], body["metric"]) == ([0, 1, 2], 7, {"num_epochs": 5}, "val_accuracy")
    assert started["remote_id"] == "ex_1" and started["status"] == "queued" and started["model_ids"] == [base["id"], idea["id"]]
    detail = lab.experiment("u", "d", started["id"])
    assert detail["result"]["status"] == "succeeded" and detail["reported"][0]["value"] == "98.1"
    assert [e["id"] for e in lab.experiments("u", "d")] == [started["id"]]
    with pytest.raises(LabError) as e:
        lab.experiment("u", "other", started["id"])
    assert e.value.code == "lab_experiment_not_found"

    lab.forget_document("d")
    assert lab.models("u", "d") == [] and lab.experiments("u", "d") == []
    with pytest.raises(LabError):
        lab.spec("u", "d")


# ----------------------------------------------------------------------------- projects (D09 §5a)
def test_each_paper_keeps_its_project_and_each_model_the_one_it_was_made_in(tmp_path):
    lab, studio = service(tmp_path, llm=LabLLM(packages=[package()]))
    assert lab.paper_project("u", "d") == {"project": "default", "chosen": False}          # nothing chosen: the setting
    lab.extract_spec("u", "d")
    base = lab.build_model("u", "d", {"title": "T"})
    assert base["project"] == "default" and studio.graph_project[base["graph_id"]] == "default"

    for project, words in (("p_look", "your role is viewer"), ("p_nowhere", "refused"), ("  ", "Name the")):
        with pytest.raises(LabError, match=words) as e:
            lab.set_paper_project("u", "d", project)
        assert e.value.code == "invalid_params"
    assert lab.paper_project("u", "d")["chosen"] is False                                  # a refused choice is not kept
    assert lab.set_paper_project("u", "d", "p_ssm") == {"project": "p_ssm", "chosen": True}
    assert lab.paper_project("u", "d2") == {"project": "p_ssm", "chosen": False}           # a new paper starts in the last one chosen
    assert lab.paper_project("u2", "d2") == {"project": "default", "chosen": False}        # another reader's choice is theirs

    idea = lab.build_model("u", "d", {"title": "T"}, role="variant", idea="wider", based_on=base["id"])
    assert idea["project"] == "default" and studio.graph_project[idea["graph_id"]] == "default"   # beside its baseline
    again = lab.build_model("u", "d", {"title": "T"})
    assert again["project"] == "p_ssm" and studio.graph_project[again["graph_id"]] == "p_ssm"
    assert again["open_url"].endswith("?project=p_ssm") and base["open_url"].endswith(base["graph_id"])
    assert [m["project"] for m in lab.models("u", "d")] == ["default", "default", "p_ssm"]  # moving the paper moved nothing

    with pytest.raises(LabError, match="different Modelwright projects") as e:
        lab.start_experiment("u", "d", [base["id"], again["id"]], "ds", [0], "acc", {}, 0)
    assert e.value.code == "invalid_params" and studio.started == []
    started = lab.start_experiment("u", "d", [base["id"], idea["id"]], "ds", [0], "acc", {}, 0)
    assert started["project"] == "default" and studio.started_in == ["default"]
    assert lab.experiment("u", "d", started["id"])["experiment"]["project"] == "default"
    assert lab.experiments("u", "d")[0]["project"] == "default"

    lab.forget_document("d")
    assert lab.paper_project("u", "d")["project"] == "default"


def test_a_lab_db_from_before_projects_keeps_its_models_in_the_set_project(tmp_path):
    import sqlite3
    db = sqlite3.connect(tmp_path / "lab.db")
    db.executescript("""
CREATE TABLE models (user_id TEXT NOT NULL, id TEXT NOT NULL, doc_id TEXT NOT NULL, graph_id TEXT NOT NULL, name TEXT NOT NULL,
    role TEXT NOT NULL, idea TEXT NOT NULL, based_on TEXT NOT NULL, valid INTEGER NOT NULL, problems TEXT NOT NULL, changes TEXT NOT NULL,
    created_at REAL NOT NULL, PRIMARY KEY (user_id, id));
CREATE TABLE experiments (user_id TEXT NOT NULL, id TEXT NOT NULL, doc_id TEXT NOT NULL, remote_id TEXT NOT NULL,
    name TEXT NOT NULL, model_ids TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (user_id, id));
INSERT INTO models VALUES ('u', 'm1', 'd', 'mg_old', 'Old', 'baseline', '', '', 1, '[]', '[]', 5.0);
INSERT INTO experiments VALUES ('u', 'e1', 'd', 'ex_old', 'Old run', '["m1"]', 6.0);""")
    db.commit()
    db.close()
    lab, studio = service(tmp_path)
    old = lab.models("u", "d")[0]
    assert (old["id"], old["project"]) == ("m1", "default") and old["open_url"].endswith("mg_old")
    assert lab.experiments("u", "d")[0]["project"] == "default"


def test_the_adapter_sends_each_request_to_its_project_and_lists_projects():
    seen = []

    def handler(request):
        seen.append(request.headers["X-Project-Id"])
        if request.url.path.endswith("/projects"):
            return httpx.Response(200, json=[{"id": "default", "name": "Default", "role": "viewer", "stats": {}},
                                             {"id": "p_1", "name": "SSM papers", "role": "maintainer"}, {"name": "no id"}])
        return httpx.Response(200, json={"components": []})

    studio = studio_over(handler)
    other = studio.within("p_1")
    other.components()
    studio.components()
    assert seen == ["p_1", "proj"] and studio.project == "proj" and other.project == "p_1" and studio.within("proj") is studio
    assert studio.projects() == [
        {"id": "default", "name": "Default", "role": "viewer", "can_build": False, "can_train": False},
        {"id": "p_1", "name": "SSM papers", "role": "maintainer", "can_build": True, "can_train": True}]
    old = studio_over(lambda r: httpx.Response(404, json={"detail": "Not Found"}))
    with pytest.raises(LabError) as e:
        old.projects()
    assert e.value.code == "lab_unsupported"


def test_an_old_modelwright_without_experiments_says_to_update_it(tmp_path):
    lab, _ = service(tmp_path, studio=FakeStudio(experiments=False))
    lab.extract_spec("u", "d")
    a = lab.build_model("u", "d", {})
    b = lab.build_model("u", "d", {}, role="variant", idea="x", based_on=a["id"])
    with pytest.raises(LabError) as e:
        lab.start_experiment("u", "d", [a["id"], b["id"]], "ds", [0], "acc", {}, 0)
    assert e.value.code == "lab_unsupported" and lab.experiments("u", "d") == []


# ----------------------------------------------------------------------------- the HTTP adapter
def studio_over(handler, url="http://127.0.0.1:8100/api/v1", **kw):
    return HttpModelStudio(url, "proj", "http://127.0.0.1:3000/studio/models/{graph_id}", 5, transport=httpx.MockTransport(handler), **kw)


def test_the_adapter_speaks_modelwrights_api():
    seen = []

    def handler(request):
        seen.append(request)
        path = request.url.path
        if path.endswith("/model-studio/components"):
            return httpx.Response(200, json={"components": COMPONENTS})
        if path.endswith("/model-studio/validate"):
            if "nodes" not in json.loads(request.content)["package"]:
                return httpx.Response(422, json={"detail": [{"loc": ["body", "package", "definitions"], "msg": "Field required"}]})
            return httpx.Response(200, json={"valid": True, "diagnostics": []})
        if path.endswith("/model-graphs") and request.method == "POST":
            return httpx.Response(201, json={"id": "mg_9", "revision": "sha256:1"})
        if path.endswith("/model-graphs/mg_gone"):
            return httpx.Response(404, json={"detail": "Graph 'mg_gone' not found"})
        if path.endswith("/model-studio/capabilities") or "/experiments" in path:
            return httpx.Response(404, json={"detail": "Not Found"})
        return httpx.Response(500, json={"detail": "boom"})

    studio = studio_over(handler, token="secret")
    assert studio.components()[0]["id"] == "core.nn.Linear@1"
    assert studio.validate({"definitions": {}, "nodes": []}) == {"valid": True, "diagnostics": []}
    bad = studio.validate({"definitions": {}})
    assert bad["valid"] is False and "definitions: Field required" in bad["diagnostics"][0]["message"]
    assert studio.create_graph({"name": "x"})["id"] == "mg_9"
    assert seen[-1].headers["X-Project-Id"] == "proj" and seen[-1].headers["Authorization"] == "Bearer secret"
    assert json.loads(seen[-1].content) == {"package": {"name": "x"}}
    with pytest.raises(LabError, match="no longer in Modelwright"):
        studio.get_graph("mg_gone")
    with pytest.raises(LabError) as e:
        studio.start_experiment({})
    assert e.value.code == "lab_unsupported" and "Update Modelwright" in str(e.value)
    status = studio.status()
    assert status["reachable"] is True and status["capabilities"] is None and "capabilities" in status["message"]
    with pytest.raises(LabError) as e:
        studio.experiment("x")
    assert e.value.code == "lab_unsupported"
    assert studio.open_url("mg 1") == "http://127.0.0.1:3000/studio/models/mg%201"


def test_the_studio_link_names_the_graphs_project():
    """ISS-0087: without it Studio opened the graph in the project the browser had open, and said it was not found."""
    studio = HttpModelStudio("http://127.0.0.1:8100/api/v1", "p_8 x", "https://mw.example/studio/models/{graph_id}?project={project}", 5,
                             transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    assert studio.open_url("mg_1") == "https://mw.example/studio/models/mg_1?project=p_8%20x"
    from doc_explainer.config import BackendConfig
    assert "{project}" in BackendConfig().modelwright.studio_url


def test_the_adapter_reports_failures_in_words():
    def down(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LabError) as e:
        studio_over(down).components()
    assert e.value.code == "lab_unavailable" and "MW_PORT=8100" in str(e.value)
    status = studio_over(down).status()
    assert status["reachable"] is False and "does not answer" in status["message"]
    with pytest.raises(LabError) as e:
        studio_over(lambda r: httpx.Response(401, json={"detail": "Sign in"})).components()
    assert e.value.code == "lab_failed" and "token_env" in str(e.value)
    with pytest.raises(LabError) as e:
        studio_over(lambda r: httpx.Response(409, json={"detail": "used by a pipeline"})).create_graph({})
    assert e.value.code == "lab_failed" and "used by a pipeline" in str(e.value)


def test_an_address_that_answers_with_web_pages_says_to_give_the_apis_address():
    """ISS-0085: modelwright.url without /api/v1 reached Modelwright's web app, and the reader saw "Expecting value: line 1 column 1"."""
    page = lambda r: httpx.Response(200, text="<!DOCTYPE html><html></html>", headers={"content-type": "text/html; charset=utf-8"})
    studio = studio_over(page, url="https://modelwright.example.org/", allow_remote=True)
    for call in (studio.components, lambda: studio.get_graph("mg_1"), lambda: studio.create_graph({})):
        with pytest.raises(LabError) as e:
            call()
        assert e.value.code == "lab_unavailable" and "a web page" in str(e.value) and "/api/v1" in str(e.value)
    status = studio.status()
    assert status["reachable"] is False and "/api/v1" in status["message"]
    plain = studio_over(lambda r: httpx.Response(200, text="hello", headers={"content-type": "text/plain"}))
    with pytest.raises(LabError, match="text/plain instead of JSON"):
        plain.components()


def test_quotes_of_a_paper_are_not_sent_to_another_computer_unless_allowed():
    calls = []
    handler = lambda r: (calls.append(r), httpx.Response(200, json={"components": []}))[1]   # noqa: E731
    with pytest.raises(LabError) as e:
        studio_over(handler, url="https://mw.example.com/api/v1").components()
    assert e.value.code == "lab_unavailable" and "allow_remote" in str(e.value) and calls == []
    assert studio_over(handler, url="https://mw.example.com/api/v1", allow_remote=True).components() == []
    assert is_local("http://localhost:8100") and is_local("http://[::1]:8100/x") and not is_local("http://10.0.0.5:8100")


# ----------------------------------------------------------------------------- through the API and the SDK, both protocols
def lab_app(tmp_path, studio):
    from test_sdk_contract import _services
    from doc_explainer.api import ApiSettings, create_app
    from doc_explainer.api.service import DocumentApiService
    from doc_explainer.orchestrator import System, SystemConfig
    from fakes import HashingEmbedder

    settings = ApiSettings(data_dir=tmp_path / "api")
    system = System(SystemConfig(data_dir=tmp_path / "system"), llm=LabLLM(packages=[package()]), embedder=HashingEmbedder(), studio=studio)
    svc = DocumentApiService(system, settings)
    _services.append(svc)
    return create_app(service=svc, settings=settings), system


@pytest.mark.parametrize("protocol", ["rest", "rpc"])
def test_the_lab_through_the_sdk(tmp_path, protocol):
    from test_sdk_contract import _close_services, sdk, sync_client  # noqa: F401 (the fixture closes the services)

    app, system = lab_app(tmp_path, FakeStudio(experiments=False))
    client = sync_client(app, protocol)
    paper = tmp_path / "2501.00001v2.md"
    paper.write_text(PAPER, encoding="utf-8")
    d = client.register_document(paper, build_graph=False, poll_interval=0.02).doc_id

    assert client.lab_status().reachable is True
    with pytest.raises(sdk.NotFoundError) as e:
        client.get_spec(d)
    assert e.value.code == "spec_not_found"
    spec = client.extract_spec(d)
    conv = next(b for b in spec.blocks if b.id == "conv")
    assert conv.source.stated and conv.source.quote.startswith("applies a 3x3")
    old = next(f for f in spec.training if f.name == "old optimizer")              # quoted from the reference list: not the paper's
    assert not old.source.stated and old.source.quote == ""

    spec.training[0].value = "AdamW"
    changed = client.update_spec(d, spec)
    assert changed.training[0].source.by_reader and not changed.training[0].source.stated
    assert client.get_spec(d).training[0].value == "AdamW"

    base = client.build_model(d)
    assert base.role == "baseline" and base.valid and base.open_url.endswith(base.graph_id) and base.project == "default"
    assert {p.id: p.can_build for p in client.lab_projects()} == {"default": True, "p_ssm": True, "p_look": False}
    assert client.lab_project(d).model_dump() == {"project": "default", "chosen": False}
    with pytest.raises(sdk.InvalidRequestError) as e:
        client.set_lab_project(d, "p_look")
    assert "viewer" in str(e.value)
    assert client.set_lab_project(d, "p_ssm").chosen is True and client.lab_project(d).project == "p_ssm"
    client.set_lab_project(d, "default")
    stamp = system.studio.graphs[base.graph_id]["x-paper"]
    assert stamp["arxiv_id"] == "2501.00001" and stamp["title"] and stamp["doc_id"] == d
    with pytest.raises(sdk.InvalidRequestError):
        client.build_model(d, role="variant", idea="")
    with pytest.raises(sdk.InvalidRequestError):
        client.build_model(d, role="something")
    idea = client.build_model(d, role="variant", idea="wider convolution", based_on=base.id)
    assert [m.id for m in client.lab_models(d)] == [base.id, idea.id]

    with pytest.raises(sdk.InvalidRequestError) as e:                              # this Modelwright has no experiments yet
        client.start_experiment(d, [base.id, idea.id], dataset="ds", seeds=[0, 1], data_seed=0, metric="val_accuracy")
    assert e.value.code == "lab_unsupported"
    system.studio.experiments_ok = True
    ex = client.start_experiment(d, [base.id, idea.id], dataset="ds", seeds=[0, 1], data_seed=0, metric="val_accuracy", settings={"num_epochs": 1})
    detail = client.lab_experiment(d, ex.id)
    assert detail.result["status"] == "succeeded" and detail.reported[0].metric == "accuracy"
    assert [x.id for x in client.lab_experiments(d)] == [ex.id]
    with pytest.raises(sdk.InvalidRequestError):                                   # one model is no comparison
        client.start_experiment(d, [base.id], dataset="ds", seeds=[0], data_seed=0, metric="m")

    client.remove_lab_model(d, idea.id)
    with pytest.raises(sdk.NotFoundError) as e:
        client.remove_lab_model(d, idea.id)
    assert e.value.code == "lab_model_not_found"
    other = sync_client(app, protocol, user_id="someone-else")
    with pytest.raises(sdk.NotFoundError) as e:                                    # another reader's paper looks like no paper
        other.lab_models(d)
    assert e.value.code == "document_not_found"
    client.delete_document(d)
    assert system.lab_store.models("default", d) == [] and system.lab_store.spec("default", d) is None


def test_without_modelwright_the_status_says_what_to_do(tmp_path):
    from test_sdk_contract import _close_services, sdk, sync_client  # noqa: F401
    app, _ = lab_app(tmp_path, None)
    status = sync_client(app, "rest").lab_status()
    assert status.reachable is False and "modelwright.url" in status.message


def test_the_status_says_whether_the_token_may_build_and_train(monkeypatch):
    def caps(role, write, run):
        return {"auth_enabled": True, "project_id": "papers", "project_role": role, "allowed": {"read": True, "write": write, "run": run},
                "required_role": {"write": "developer", "run": "developer"}}

    def over(answer, **kw):
        def handler(request):
            if request.url.path.endswith("/auth/capabilities"):
                return answer(request)
            return httpx.Response(200, json={"components": [], "programs": ["supervised"]})
        return studio_over(handler, token_env="MODELWRIGHT_TOKEN", **kw)

    unsigned = over(lambda r: httpx.Response(401, json={"detail": "Authentication required"})).status()
    assert unsigned["reachable"] and not unsigned["auth"]["ok"] and "MODELWRIGHT_TOKEN=lft_" in unsigned["message"]
    refused = over(lambda r: httpx.Response(401, json={"detail": "bad"}), token="lft_old").status()
    assert "did not accept the token in MODELWRIGHT_TOKEN" in refused["message"] and refused["capabilities"] is None
    viewer = over(lambda r: httpx.Response(200, json=caps("viewer", False, False)), token="lft_v").status()
    assert viewer["auth"]["role"] == "viewer" and not viewer["auth"]["can_build"]
    assert "role is viewer; to build or train models it needs developer" in viewer["message"]
    dev = over(lambda r: httpx.Response(200, json=caps("developer", True, True)), token="lft_d").status()
    assert dev["auth"]["can_build"] and dev["auth"]["can_train"] and dev["message"] == "Modelwright is ready."
    seen = []
    over(lambda r: (seen.append(r.headers.get("Authorization")), httpx.Response(200, json=caps("developer", True, True)))[1], token="lft_d").status()
    assert seen == ["Bearer lft_d"]

    from doc_explainer.config.backend import ModelwrightConfig
    monkeypatch.setenv("MY_MW_TOKEN", "lft_from_env")
    studio = HttpModelStudio.from_config(ModelwrightConfig(token_env="MY_MW_TOKEN"))
    assert studio._http.headers["Authorization"] == "Bearer lft_from_env" and studio._http.headers["X-Project-Id"] == "default"
    monkeypatch.delenv("MY_MW_TOKEN")
    assert "Authorization" not in HttpModelStudio.from_config(ModelwrightConfig(token_env="MY_MW_TOKEN"))._http.headers
