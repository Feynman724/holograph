import os

from p1.paths import texbin


def test_texbin_prefers_override_and_falls_back_to_path(tmp_path, monkeypatch):
    override = tmp_path / "override"
    on_path = tmp_path / "on_path"
    name = "xelatex.exe" if os.name == "nt" else "xelatex"
    for directory in (override, on_path):
        directory.mkdir()
        executable = directory / name
        executable.touch()
        executable.chmod(0o755)

    monkeypatch.setenv("FN_TEXBIN", str(override))
    monkeypatch.setenv("PATH", str(on_path))
    assert texbin() == str(override)

    (override / name).unlink()
    assert texbin() == str(on_path)


def test_holograph_data_keeps_code_root_separate(tmp_path, monkeypatch):
    import holograph.env as env

    old = os.getcwd()
    monkeypatch.setenv("HOLOGRAPH_DATA", str(tmp_path))
    monkeypatch.setattr(env, "DATA_ROOT", str(tmp_path), raising=False)
    try:
        env.setup()
        assert env.DATA == str(tmp_path)
        assert env.ROOT != env.DATA
        assert os.path.isdir(os.path.join(env.ROOT, "p1"))
        assert os.getcwd() == str(tmp_path)
    finally:
        os.chdir(old)
