import json
import subprocess

import pytest

import sx
from sx import knowledge, proposals, sync
from sx.store import Store

pytestmark = pytest.mark.skipif(subprocess.run(["git", "--version"], capture_output=True).returncode != 0, reason="git")


def make_run(tmp, store, score):
    import os
    os.environ["SX_DIR"] = str(store.root)
    run = sx.init(config={"lr": score}, benchmark="ds")
    run.log({"final/score": score}, step=1)
    run.finish()
    return run.id


def test_merge3():
    base = {"entries": [{"id": "k-1", "title": "a", "updated": 1}], "tags": ["x"]}
    ours = {"entries": [{"id": "k-1", "title": "a2", "updated": 3}, {"id": "k-2-mac", "title": "m"}], "tags": ["x", "y"]}
    theirs = {"entries": [{"id": "k-1", "title": "a3", "updated": 5}, {"id": "k-2-pc", "title": "p"}], "tags": []}
    m = sync.merge3(base, ours, theirs)
    assert [e["id"] for e in m["entries"]] == ["k-1", "k-2-mac", "k-2-pc"]
    assert m["entries"][0]["title"] == "a3"  # newer edit wins
    assert m["tags"] == ["y"]  # x removed on one side, y added on the other


def test_two_machines(tmp_path, monkeypatch):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    a, b = Store(tmp_path / "a" / ".sx"), Store(tmp_path / "b" / ".sx")

    monkeypatch.setenv("SX_DIR", str(a.root))
    old = make_run(tmp_path, a, 1.0)  # created before sharing: no suffix
    sync.init(a, remote=str(remote), device="mac")
    sync.sync(a)
    k = knowledge.add(a, "ds", {"title": "shared note", "body": f"see {old}"})

    sync.sync(a)
    sync.init(b, remote=str(remote), device="pc")
    sync.sync(b)
    assert b.load_manifest(old)["config"]["lr"] == 1.0
    assert b.query_runs()  # index rebuilt

    # both machines work at the same time
    ra = make_run(tmp_path, a, 2.0)
    monkeypatch.setenv("SX_DIR", str(b.root))
    rb = make_run(tmp_path, b, 3.0)
    assert ra.endswith("-mac") and rb.endswith("-pc") and ra != rb
    knowledge.update(a, "ds", k["id"], {"body": "edited on mac"})  # same file edited on both machines
    knowledge.add(b, "ds", {"title": "pc note"})
    pa = proposals.add(a, "ds", {"title": "from mac", "changes": {}})
    pb = proposals.add(b, "ds", {"title": "from pc", "changes": {}})
    assert pa["id"] != pb["id"]

    for s, who in ((a, "mac"), (b, "pc")):  # both machines add a note to the same run
        with open(s.run_dir(old) / "notes.md", "a") as f:
            f.write(f"note from {who}\n")

    sync.sync(a)  # mac pushes first (incl. its knowledge note)
    r = sync.sync(b)  # pc merges
    assert ra in r["received"]
    sync.sync(a)
    for s in (a, b):
        ids = {x["id"] for x in s.query_runs()}
        assert {old, ra, rb} <= ids
        assert {p["title"] for p in proposals.load(s, "ds")} == {"from mac", "from pc"}
        notes = knowledge.load(s, "ds")
        assert [e["title"] for e in notes] == ["shared note", "pc note"]
        assert notes[0]["body"] == "edited on mac"
        run_notes = (s.run_dir(old) / "notes.md").read_text()
        assert "note from mac" in run_notes and "note from pc" in run_notes
    assert not (b.root / "sx.db").read_bytes() == b""  # db stays local
    tracked = subprocess.run(["git", "-C", str(a.root), "ls-files"], capture_output=True, text=True).stdout
    assert "sx.db" not in tracked and "local.json" not in tracked


def test_running_run_syncs_on_its_own(tmp_path, monkeypatch):
    """In a shared workspace a run pushes itself when it starts and ends (other machines see it live)."""
    import time

    import sx
    from sx import sync as sxsync
    from sx.store import Store

    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    a = Store(tmp_path / "a" / ".sx")
    monkeypatch.setenv("SX_DIR", str(a.root))
    sxsync.init(a, remote=str(remote), device="mac")
    sxsync.sync(a)
    monkeypatch.setenv("SX_AUTOSYNC", "0.01")
    run = sx.init(config={"lr": 1.0})
    run.log({"loss": 1.0}, step=1)
    run.finish()
    deadline = time.time() + 60
    while time.time() < deadline:
        out = subprocess.run(["git", "--git-dir", str(remote), "log", "--format=%s", "main"], capture_output=True, text=True).stdout
        files = subprocess.run(["git", "--git-dir", str(remote), "ls-tree", "-r", "--name-only", "main"], capture_output=True, text=True).stdout
        if f"runs/{run.id}/metrics.jsonl" in files and '"finished"' in subprocess.run(
                ["git", "--git-dir", str(remote), "show", f"main:runs/{run.id}/manifest.json"], capture_output=True, text=True).stdout:
            break
        time.sleep(0.5)
    else:
        raise AssertionError(f"run not pushed: {out}")
