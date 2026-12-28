import sqlite3
from pathlib import Path

import py7zr
import pytest

from tests.tools.archivist.test_recovery_bundle_r9 import _make_db, _make_vault
from tools.archivist import scheduled_backup
from tools.archivist.recovery_bundle import restore_recovery_bundle
from tools.archivist.scheduled_backup import BackupError, run_backup

PASSPHRASE = "test passphrase only"


@pytest.fixture
def sources(tmp_path: Path) -> dict[str, Path]:
    vault = _make_vault(tmp_path)
    data = tmp_path / "data"
    runtime = data / "vault_runtime" / "test-vault"
    _make_db(runtime / "portfolio" / "transactions.sqlite3")
    _make_db(runtime / "vector" / "chroma.sqlite3")
    _make_db(data / "webui_state.sqlite")
    _make_db(data / "checkpoints.sqlite")
    (data / "backup_passphrase.dpapi").write_text("secret", encoding="ascii")
    (data / "theses").mkdir()
    (data / "theses" / "NVDA.json").write_text("{}", encoding="utf-8")
    return {"vault_root": vault, "data_root": data, "backup_dir": tmp_path / "backups", "passphrase": PASSPHRASE}


def _open(archive, folder: Path) -> Path:
    with py7zr.SevenZipFile(archive, "r", password=PASSPHRASE) as opened:
        opened.extractall(folder)
    return next(folder.iterdir())


def test_backup_holds_the_live_data_and_leaves_out_what_can_be_rebuilt(sources, tmp_path):
    result = run_backup(**sources)

    assert result["vault_files"] == 3
    restore_recovery_bundle(bundle_root=_open(result["archive"], tmp_path / "opened"), restore_root=tmp_path / "restored")
    runtime = tmp_path / "restored" / "runtime"
    with sqlite3.connect(runtime / "data" / "webui_state.sqlite") as conn:
        assert conn.execute("SELECT value FROM events").fetchall() == [("one",)]
    assert (runtime / "test-vault" / "portfolio" / "transactions.sqlite3").is_file()
    assert (runtime / "data" / "theses" / "NVDA.json").is_file()
    assert not (runtime / "test-vault" / "vector").exists()
    assert not (runtime / "data" / "checkpoints.sqlite").exists()
    assert not (runtime / "data" / "vault_runtime").exists()
    assert not (runtime / "data" / "backup_passphrase.dpapi").exists()
    assert {p.name for p in sources["backup_dir"].iterdir()} - {".backup.lock"} == {Path(result["archive"]).name}


def test_the_file_opens_only_with_the_password_and_hides_the_names(sources, tmp_path):
    archive = Path(run_backup(**sources)["archive"])

    assert b"bundle-manifest" not in archive.read_bytes()
    with pytest.raises(Exception):
        with py7zr.SevenZipFile(archive, "r", password="wrong password") as wrong:
            wrong.extractall(tmp_path / "wrong")


def test_without_a_password_nothing_is_written(sources):
    with pytest.raises(BackupError, match="WEBUI_PASSWORD"):
        run_backup(**{**sources, "passphrase": ""})
    assert not sources["backup_dir"].exists()


def test_rotation_deletes_only_the_oldest_backups_made_here(sources):
    folder = sources["backup_dir"]
    for name in ("bundle-20260101T000000Z", "bundle-20260103T000000Z", "my-own-copy"):
        (folder / name).mkdir(parents=True)
    for day in ("02", "04"):
        (folder / f"invest-agents-202601{day}T000000Z.7z").write_bytes(b"old")

    result = run_backup(**sources, keep=3)

    assert result["removed"] == ["bundle-20260101T000000Z", "invest-agents-20260102T000000Z.7z"]
    assert (folder / "bundle-20260103T000000Z").is_dir() and (folder / "my-own-copy").is_dir()
    assert (folder / "invest-agents-20260104T000000Z.7z").is_file() and Path(result["archive"]).is_file()


def test_failed_verification_keeps_older_backups(sources, monkeypatch):
    old = sources["backup_dir"] / "bundle-20260101T000000Z"
    old.mkdir(parents=True)

    def fail(**kwargs):
        raise BackupError("hash mismatch")

    monkeypatch.setattr(scheduled_backup, "restore_recovery_bundle", fail)
    with pytest.raises(BackupError):
        run_backup(**sources, keep=1)

    assert sorted(p.name for p in sources["backup_dir"].iterdir() if p.is_dir()) == [old.name]


def test_leftovers_of_an_interrupted_run_are_cleared(sources):
    leftover = sources["backup_dir"] / ".staging-20260101T000000Z" / "vault"
    leftover.mkdir(parents=True)

    run_backup(**sources)

    assert not leftover.parent.exists()


def test_backup_folder_inside_the_data_is_refused(sources):
    with pytest.raises(BackupError):
        run_backup(**{**sources, "backup_dir": sources["data_root"] / "backups"})


def test_the_scheduled_job_uses_the_web_password_and_tells_when_it_failed(sources, tmp_path, monkeypatch):
    from scripts import backup_data

    notices = []
    monkeypatch.setattr(backup_data, "load_dotenv", lambda *args: None)
    monkeypatch.setattr(backup_data, "show_desktop_notice", lambda *args: notices.append(args))
    monkeypatch.setattr(backup_data, "run_backup", lambda **kwargs: run_backup(
        **{**kwargs, "vault_root": sources["vault_root"], "data_root": sources["data_root"]}
    ))
    monkeypatch.setattr("sys.argv", ["backup_data", "--backup-dir", str(sources["backup_dir"])])
    monkeypatch.setenv("WEBUI_PASSWORD", "")
    assert backup_data.main() == 1 and len(notices) == 1

    monkeypatch.setenv("WEBUI_PASSWORD", PASSPHRASE)
    assert backup_data.main() == 0 and len(notices) == 1
    [archive] = sources["backup_dir"].glob("*.7z")
    assert _open(archive, tmp_path / "opened").name.startswith("bundle-")
