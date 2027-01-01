"""The build of the program without Python (D26): what goes into a pack besides its package folders."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_binary  # noqa: E402


def test_a_pack_carries_the_metadata_of_its_packages(tmp_path):
    """kokoro-onnx reads its own version when it loads; without its .dist-info in the pack it failed in the released program."""
    for name in ("PyYAML-6.0.3.dist-info", "pyyaml_extra-1.0.dist-info", "other-1.0.dist-info"):
        (tmp_path / name).mkdir()
    found = build_binary.metadata_folders(Path(sys.executable), tmp_path, ["yaml"])
    assert found == ["PyYAML-6.0.3.dist-info"]


def test_every_pack_holds_the_package_it_needs():
    for name, pack in build_binary.PACKS.items():
        assert pack["needs"] in pack["folders"], name
        assert pack["needs"] in build_binary.EXCLUDE, name              # never also inside the program
