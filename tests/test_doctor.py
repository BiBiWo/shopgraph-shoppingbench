from pathlib import Path

from shopgraph.common.doctor import (
    _credential_is_configured,
    _product_data_status,
    environment_status,
)


def test_product_data_status_detects_git_lfs_pointer(tmp_path: Path):
    resources = tmp_path / "resources"
    resources.mkdir()
    (resources / "documents.jsonl.gz").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n"
    )
    assert _product_data_status(tmp_path) == "git_lfs_pointer"


def test_product_data_status_prefers_expanded_data(tmp_path: Path):
    resources = tmp_path / "resources"
    resources.mkdir()
    expanded = resources / "documents.jsonl"
    expanded.write_bytes(b"x" * 1_000_001)
    assert _product_data_status(tmp_path) == "expanded"


def test_environment_status_detects_bundled_java(tmp_path: Path, monkeypatch):
    java = tmp_path / ".conda-env/bin/java"
    java.parent.mkdir(parents=True)
    java.touch()
    monkeypatch.setattr("shopgraph.common.doctor.shutil.which", lambda _name: None)
    monkeypatch.setattr("shopgraph.common.doctor.httpx.get", lambda *args, **kwargs: _OkResponse())

    assert environment_status("http://127.0.0.1:5631", tmp_path)["java"] is True


class _OkResponse:
    def raise_for_status(self):
        return None


def test_placeholder_credential_is_not_configured(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "replace-me")

    assert _credential_is_configured("OPENAI_API_KEY") is False


def test_environment_status_uses_selected_model_key(monkeypatch):
    monkeypatch.setenv("MODEL_API_KEY_ENV", "SCHOOL_API_KEY")
    monkeypatch.setenv("SCHOOL_API_KEY", "configured")
    monkeypatch.setattr("shopgraph.common.doctor.httpx.get", lambda *args, **kwargs: _OkResponse())

    status = environment_status("http://127.0.0.1:5631")

    assert status["model_api_key_env"] == "SCHOOL_API_KEY"
    assert status["model_api_key"] is True
