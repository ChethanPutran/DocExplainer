"""A question about a picture: it reaches the model that can see, and nothing else changes."""
import base64

import pytest
from fakes import Brain

from doc_explainer.orchestrator.llm_client import LLMJsonClient
from doc_explainer.api.llm_settings import _test_picture

PICTURE = _test_picture()


@pytest.fixture
def brain():
    return Brain()


class Model:
    """Just enough of a wrapper to see what was sent to it."""
    max_tokens = 100

    def __init__(self, name):
        self.name, self.sent, self._limiter, self._last_request_at = name, [], object(), 0.0

    def set_parser(self, parser):
        pass

    def set_prompt_template(self, *a, **kw):
        pass

    def token_budgets(self):
        return [100]

    def _wait_for_rate_limit(self):
        pass

    def get_model(self):
        return self

    def stream(self, request):
        self.sent.append(request)
        yield self.name


def test_a_request_with_a_picture_goes_to_the_vision_model_as_an_image():
    text, eyes = Model("text"), Model("eyes")
    client = LLMJsonClient(text, eyes)
    assert "".join(client.stream_text("s", "u")) == "text" and text.sent == ["s\n\nu"]
    assert "".join(client.stream_text("s", "u", image=PICTURE)) == "eyes"
    parts = eyes.sent[0][0].content
    assert parts[0] == {"type": "text", "text": "s\n\nu"}
    assert parts[1]["image_url"]["url"] == f"data:image/png;base64,{PICTURE}"
    assert eyes._limiter is text._limiter                          # one account, one rate limit
    client.use(text)                                               # a model that sees does both
    assert "".join(client.stream_text("s", "u", image=PICTURE)) == "text"


def test_the_test_picture_is_a_real_png():
    import fitz
    assert fitz.Pixmap(base64.b64decode(PICTURE)).width == 32


def test_a_picture_sent_with_a_question_reaches_the_model_and_only_a_png_is_taken(tmp_path, brain):
    from test_api import doc_id, make_client

    seen = []
    plain = brain.stream_text
    brain.stream_text = lambda system, user, image=None: (seen.append((user, image)), plain(system, user))[1]
    client = make_client(tmp_path, brain)
    d = doc_id(client)
    r = client.post(f"/v1/documents/{d}/chat", json={"text": "What is this?", "image": PICTURE})
    assert r.status_code == 200 and seen[-1][1] == PICTURE and "picture" in seen[-1][0]
    client.post(f"/v1/documents/{d}/chat", json={"text": "And without one?"})
    assert seen[-1][1] is None and "attached it as a picture" not in seen[-1][0]
    for bad in ("not base64!", base64.b64encode(b"GIF89a").decode()):
        assert client.post(f"/v1/documents/{d}/chat", json={"text": "x", "image": bad}).status_code == 422
