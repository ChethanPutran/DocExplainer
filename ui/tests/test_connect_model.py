"""Connect a model (D29): the key given in Settings > Model, the file it goes to, and Settings opening by itself at start."""
import stat
from types import SimpleNamespace

import pytest

from doc_explainer_ui.gui.managers.window_manager import WindowManager
from doc_explainer_ui.gui.utils.keys_file import KeyNotSaved, save_key
from doc_explainer_ui.gui.windows.settings_window import ModelPage


def test_the_key_file_is_the_readers_alone_and_keeps_its_other_lines(tmp_path):
    file = tmp_path / "sub" / ".env"
    save_key(file, "AIROUTER_API_KEY", "sk-one")
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    file.write_text("# my note\nOTHER=1\n" + file.read_text())
    save_key(file, "AIROUTER_API_KEY", "sk-two")
    assert file.read_text() == "# my note\nOTHER=1\nAIROUTER_API_KEY='sk-two'\n"
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    save_key(file, "AIROUTER_API_KEY", None)
    assert file.read_text() == "# my note\nOTHER=1\n"
    assert not [p for p in file.parent.iterdir() if p.name.startswith(".keys-")]       # no half-written copy left


@pytest.mark.parametrize("name, value", [("not a name", "k"), ("K", "two words"), ("K", "line\nINJECTED=1")])
def test_what_cannot_be_one_line_is_refused(tmp_path, name, value):
    with pytest.raises(KeyNotSaved):
        save_key(tmp_path / ".env", name, value)
    assert not (tmp_path / ".env").exists()


def _info(keys_file, key_set=False, source="", connected=None):
    provider = SimpleNamespace(name="airouter", default_model="a/b", default_vision_model="", key_env="AIROUTER_API_KEY",
                               key_set=key_set, key_source=source)
    return SimpleNamespace(provider="airouter", model="a/b", providers=[provider], env_override=[], keys_file=str(keys_file),
                           connected=key_set if connected is None else connected)


def test_a_key_pasted_in_settings_is_written_and_the_server_takes_it(qapp, pump, tmp_path):
    file = tmp_path / ".env"
    state = {"info": _info(file)}

    def reload_keys():
        assert "sk-pasted" in file.read_text()          # written before the server is asked to read it
        state["info"] = _info(file, key_set=True, source="app")
        return state["info"]

    client = SimpleNamespace(get_llm=lambda: state["info"], reload_keys=reload_keys, llm_models=lambda p: [])
    page = ModelPage(client, local=True)
    assert pump(lambda: page.provider.currentText() == "airouter")
    assert "Missing" in page.key.text() and not page.key_editor.isHidden() and not page.apply_button.isEnabled()
    page.key_input.setText("  sk-pasted ")
    page.key_save.click()
    assert pump(lambda: "The key is saved" in page.status.text())
    assert page.key_input.text() == "" and page.apply_button.isEnabled() and str(file) in page.key.text()
    assert "sk-pasted" not in page.key.text() + page.status.text()


def test_a_key_is_never_asked_for_a_server_elsewhere_nor_over_the_environment(qapp, pump, tmp_path):
    for local, info in ((False, _info(tmp_path / ".env")), (True, _info(tmp_path / ".env", key_set=True, source="environment"))):
        page = ModelPage(SimpleNamespace(get_llm=lambda info=info: info, llm_models=lambda p: []), local=local)
        assert pump(lambda: page.provider.currentText() == "airouter")
        assert page.key_editor.isHidden()
    assert "environment" in page.key.text()


class _Bg:
    def run(self, fn, on_done=None, on_error=None):
        on_done(fn(None, None))


def _manager(info, url="http://127.0.0.1:8000", tour=None):
    wm = object.__new__(WindowManager)
    wm.config = SimpleNamespace(server=SimpleNamespace(url=url))
    wm.client = SimpleNamespace(get_llm=lambda: info)
    wm._bg, wm.main_window, wm.offered = _Bg(), SimpleNamespace(tour=tour), []
    wm.offer_key = wm.offered.append
    return wm


def test_settings_open_by_themselves_only_when_the_local_model_has_no_key(tmp_path):
    wm = _manager(_info(tmp_path / ".env"))
    wm.ask_for_key()
    assert len(wm.offered) == 1 and "AIROUTER_API_KEY" in wm.offered[0] and "skip" in wm.offered[0]
    for quiet in (_manager(_info(tmp_path / ".env", key_set=True)), _manager(_info(tmp_path / ".env"), url="https://far.example")):
        quiet.ask_for_key()
        assert quiet.offered == []


def test_the_tour_comes_first(tmp_path):
    waiting = []
    tour = SimpleNamespace(finished=SimpleNamespace(connect=waiting.append))
    wm = _manager(_info(tmp_path / ".env"), tour=tour)
    wm.ask_for_key()
    assert wm.offered == [] and len(waiting) == 1
    waiting[0]()
    assert len(wm.offered) == 1
