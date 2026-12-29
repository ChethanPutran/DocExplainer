"""Scanned pages read by the vision model (D27 section 4, Y3): one request a page with its picture, metered as OCR, a failure said and never
replaced by the local engine, and the choice switchable while the service runs."""
import os
import base64

import pymupdf
import pytest
import yaml
from fastapi.testclient import TestClient

from doc_explainer.api import ApiSettings, create_app
from doc_explainer.api.service import DocumentApiService
from doc_explainer.core.document.parsers import default_registry
from doc_explainer.core.usage import charged_to, current_charge
from doc_explainer.orchestrator import System, SystemConfig
from doc_explainer.orchestrator.ocr_online import OcrError, ScannedPages, VisionPageReader, paragraphs_of

from fakes import Brain, HashingEmbedder
from test_api import rpc


def scanned_pdf(path, pages=2):
    """Each page is only a picture (of text): no text layer at all."""
    picture = pymupdf.open()
    p = picture.new_page(width=300, height=120)
    p.insert_text((20, 60), "Chlorophyll absorbs light.", fontsize=14)
    png = p.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page(width=300, height=400)
        page.insert_image(pymupdf.Rect(0, 0, 300, 400), stream=png)
    doc.save(str(path))
    return path


class Vision:
    """A fake JsonLLM: what it was sent, with which charge; it answers each page with its paragraphs."""

    def __init__(self, answer=None, fail=False):
        self.calls, self.answer, self.fail = [], answer, fail

    def ask_json(self, system, user, image=None):
        self.calls.append({"system": system, "user": user, "image": image, "charge": current_charge()})
        if self.fail:
            raise ConnectionError("no route to the provider")
        return self.answer or {"paragraphs": [f"Page text number {len(self.calls)} about chlorophyll.", "  A second   paragraph. "]}


def never(page):
    raise AssertionError("the local OCR engine was used while scanned pages are read online")


def test_each_scanned_page_is_one_request_with_its_picture_and_is_charged_as_ocr(tmp_path):
    vision = Vision()
    registry = default_registry(ScannedPages("online", VisionPageReader(vision), local=never))
    with charged_to("me", "knowledge", "scan"):
        parsed = registry.parse(scanned_pdf(tmp_path / "scan.pdf"))
    assert len(vision.calls) == 2
    first = vision.calls[0]
    assert base64.b64decode(first["image"])[:8] == b"\x89PNG\r\n\x1a\n" and "JSON" in first["system"] and "paragraphs" in first["user"]
    assert (first["charge"].user_id, first["charge"].activity, first["charge"].doc_id) == ("me", "ocr", "scan")
    texts = [b.text for b in parsed.blocks]
    assert "Page text number 1 about chlorophyll." in texts and "A second paragraph." in texts and "Page text number 2 about chlorophyll." in texts


def test_a_failing_vision_model_is_said_and_the_local_engine_never_reads(tmp_path):
    registry = default_registry(ScannedPages("online", VisionPageReader(Vision(fail=True)), local=never))
    with pytest.raises(Exception, match="could not read scanned page 1.*no route to the provider.*on this computer"):
        registry.parse(scanned_pdf(tmp_path / "scan.pdf", pages=1))
    for bad in ({"text": "x"}, {"paragraphs": "x"}, ["x"]):
        with pytest.raises(OcrError):
            paragraphs_of(bad)
    assert paragraphs_of({"paragraphs": ["a  b", "", 3, " c "]}) == ["a b", "c"]


def test_local_reading_never_asks_the_model(tmp_path):
    vision = Vision()
    read = ScannedPages("local", VisionPageReader(vision), local=lambda page: [[((10, 10, 200, 22), "Read here.")]])
    parsed = default_registry(read).parse(scanned_pdf(tmp_path / "scan.pdf", pages=1))
    assert vision.calls == [] and [b.text for b in parsed.blocks if b.text] == ["Read here."]
    with pytest.raises(ValueError, match="use local or online"):
        ScannedPages("cloud", VisionPageReader(vision))


def test_a_scanned_document_is_ingested_with_the_text_the_vision_model_read(tmp_path):
    system = System(SystemConfig(data_dir=tmp_path / "s", ocr_where="online"), llm=Brain(), embedder=HashingEmbedder())
    vision = Vision()
    system.scanned._online, system.scanned._local = VisionPageReader(vision), never
    report = system.ingest(scanned_pdf(tmp_path / "scan.pdf"), "scan", build_knowledge=False)
    assert report.chunks >= 1 and len(vision.calls) == 2
    assert "chlorophyll" in " ".join(n.text for n in system.structure("scan").nodes).lower()


@pytest.fixture
def env(tmp_path, monkeypatch):
    for name in ("DOC_EXPLAINER_LLM_PROVIDER", "DOC_EXPLAINER_LLM_MODEL", "DOC_EXPLAINER_OCR_WHERE"):
        monkeypatch.delenv(name, raising=False)
    llm_file, backend_file = tmp_path / "llm_config.yaml", tmp_path / "backend_config.yaml"
    llm_file.write_text("llm:\n  provider: airouter\n")
    backend_file.write_text("# my notes\n")
    system = System(SystemConfig(data_dir=tmp_path / "s"), llm=Brain(), embedder=HashingEmbedder())
    service = DocumentApiService(system, ApiSettings(data_dir=tmp_path / "a", llm_config_path=str(llm_file),
                                                     backend_config_path=str(backend_file)))
    service.llm.price_of = lambda provider, model: (1.0, 3.0)
    yield TestClient(create_app(service=service, settings=service._settings)), service, backend_file
    service.close()


def test_the_choice_is_switched_and_saved_over_rest_rpc_and_the_sdk(env):
    from doc_explainer_sdk import DocExplainerClient
    client, service, file = env
    info = client.get("/v1/ocr").json()
    assert (info["where"], info["provider"], info["vision_model"]) == ("local", "airouter", "tencent/hy4-flash")
    assert info["price_per_page"] == pytest.approx((1.0 + 3.0) * 1500 / 2 / 1e6)
    assert client.put("/v1/ocr", json={"where": "online"}).json()["where"] == "online" and service._sys.scanned.where == "online"
    assert file.read_text().startswith("# my notes") and yaml.safe_load(file.read_text())["ocr"] == {"where": "online"}
    assert rpc(client, "ocr.set", {"where": "local"}).json()["result"]["where"] == "local"
    assert client.put("/v1/ocr", json={"where": "cloud"}).status_code == 422
    sdk = DocExplainerClient(base_url="http://testserver", http_client=client)
    assert sdk.set_ocr("online").where == "online" and sdk.ocr().where == "online"


def test_a_pack_downloaded_while_the_service_runs_is_taken_up_for_local_reading(tmp_path, monkeypatch):
    """D26 X8: the program without Python has no RapidOCR until its pack is downloaded; the service finds the pack without a restart."""
    from doc_explainer.core.document import ocr
    from doc_explainer.orchestrator import ocr_online, packs
    pack, path = tmp_path / "ocr" / "0.1", []
    env = {packs.VARIABLE: f"{pack}{os.pathsep}{tmp_path / 'never'}"}
    assert not packs.activate(env, path) and path == []                   # not downloaded yet
    pack.mkdir(parents=True)
    assert packs.activate(env, path) and path == [str(pack)] and not packs.activate(env, path)
    retried = []
    monkeypatch.setattr(ocr, "installed", lambda: False)
    monkeypatch.setattr(packs, "activate", lambda: True)
    monkeypatch.setattr(ocr, "retry", lambda: retried.append(1))
    monkeypatch.setattr(ocr, "local_reader", lambda page: [[((0, 0, 1, 1), "read")]])
    assert ocr_online.local_with_packs("page") == [[((0, 0, 1, 1), "read")]] and retried == [1]


def test_the_service_says_whether_local_ocr_is_here(env, monkeypatch):
    from doc_explainer.core.document import ocr
    client, _service, _file = env
    assert client.get("/v1/ocr").json()["local_ready"] is True
    monkeypatch.setattr(ocr, "installed", lambda: False)
    assert client.get("/v1/ocr").json()["local_ready"] is False
