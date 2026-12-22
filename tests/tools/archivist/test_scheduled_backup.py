import os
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
    return {"vault_root": vault, "data_root": data, "backup_dir": tmp_path / "backups"}


def test_backup_holds_the_live_data_and_leaves_out_what_can_be_rebuilt(sources, tmp_path):
    result = run_backup(**sources)

    assert result["vault_files"] == 3
    restore_recovery_bundle(bundle_root=result["bundle"], restore_root=tmp_path / "restored")
    runtime = tmp_path / "restored" / "runtime"
    with sqlite3.connect(runtime / "data" / "webui_state.sqlite") as conn:
        assert conn.execute("SELECT value FROM events").fetchall() == [("one",)]
    assert (runtime / "test-vault" / "portfolio" / "transactions.sqlite3").is_file()
    assert (runtime / "data" / "theses" / "NVDA.json").is_file()
    assert not (runtime / "test-vault" / "vector").exists()
    assert not (runtime / "data" / "checkpoints.sqlite").exists()
    assert not (runtime / "data" / "vault_runtime").exists()
    assert not (runtime / "data" / "backup_passphrase.dpapi").exists()
    assert [p.name for p in sources["backup_dir"].glob(".staging-*")] == []


def test_cloud_copy_is_encrypted_and_restorable(sources, tmp_path):
    cloud = tmp_path / "cloud"
    cloud.mkdir()

    result = run_backup(**sources, cloud_dir=cloud, passphrase=PASSPHRASE)

    assert result["cloud_error"] is None
    archive = Path(result["cloud_copy"])
    assert [p.name for p in cloud.iterdir()] == [archive.name]
    assert b"bundle-manifest" not in archive.read_bytes()
    with pytest.raises(Exception):
        with py7zr.SevenZipFile(archive, "r", password="wrong passphrase") as wrong:
            wrong.extractall(tmp_path / "wrong")
    with py7zr.SevenZipFile(archive, "r", password=PASSPHRASE) as opened:
        opened.extractall(tmp_path / "opened")
    bundle = next((tmp_path / "opened").iterdir())
    assert restore_recovery_bundle(bundle_root=bundle, restore_root=tmp_path / "restored")["status"] == "PASS"


@pytest.mark.parametrize("passphrase, folder_exists", [(None, True), (PASSPHRASE, False)])
def test_cloud_problem_keeps_the_local_backup_and_never_uploads_plain_data(
    sources, tmp_path, passphrase, folder_exists
):
    cloud = tmp_path / "cloud"
    if folder_exists:
        cloud.mkdir()

    result = run_backup(**sources, cloud_dir=cloud, passphrase=passphrase)

    assert Path(result["bundle"]).is_dir()
    assert result["cloud_copy"] is None
    assert result["cloud_error"]
    assert not folder_exists or list(cloud.iterdir()) == []


def test_rotation_deletes_only_the_oldest_backups_made_here(sources):
    folder = sources["backup_dir"]
    for name in ("bundle-20260101T000000Z", "bundle-20260102T000000Z", "my-own-copy"):
        (folder / name).mkdir(parents=True)

    result = run_backup(**sources, keep=2)

    assert result["removed"] == ["bundle-20260101T000000Z"]
    assert (folder / "bundle-20260102T000000Z").is_dir()
    assert (folder / "my-own-copy").is_dir()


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


@pytest.mark.skipif(os.name != "nt", reason="Windows data protection")
def test_passphrase_saved_by_powershell_can_be_read(tmp_path, monkeypatch):
    import subprocess

    from scripts import backup_data

    saved = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         f"ConvertTo-SecureString '{PASSPHRASE}' -AsPlainText -Force | ConvertFrom-SecureString"],
        check=True, capture_output=True, text=True,
    ).stdout
    path = tmp_path / "passphrase.dpapi"
    path.write_text(saved, encoding="ascii")
    monkeypatch.setattr(backup_data, "PASSPHRASE_FILE", path)

    assert backup_data.read_passphrase() == PASSPHRASE


def test_unreadable_passphrase_still_makes_the_local_backup(sources, tmp_path, monkeypatch):
    from scripts import backup_data

    def fail():
        raise OSError("cannot decrypt")

    cloud = tmp_path / "cloud"
    cloud.mkdir()
    monkeypatch.setattr(backup_data, "read_passphrase", fail)
    monkeypatch.setattr(backup_data, "show_desktop_notice", lambda *args: None)
    monkeypatch.setattr(backup_data, "run_backup", lambda **kwargs: run_backup(
        **{**kwargs, "vault_root": sources["vault_root"], "data_root": sources["data_root"]}
    ))
    monkeypatch.setattr(
        "sys.argv", ["backup_data", "--backup-dir", str(sources["backup_dir"]), "--cloud-dir", str(cloud)]
    )

    assert backup_data.main() == 2
    assert len(list(sources["backup_dir"].glob("bundle-*"))) == 1
    assert list(cloud.iterdir()) == []
