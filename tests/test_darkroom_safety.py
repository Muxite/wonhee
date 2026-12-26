"""Darkroom: what goes wrong and must stay safe. A broken raw, a full disk, two processes at once, and never a
file that is not ours.

design: docs/specs/2026-12-26-darkroom-design.md (Contract)
"""
from __future__ import annotations

import errno
import multiprocessing as mp
import shutil
from pathlib import Path

import pytest

from tests.darkroom_kit import developed, jpeg, raw_stub
from wonhee.darkroom import book, engine, export, raw
from wonhee.darkroom.recipe import Recipe, put


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("WONHEE_DARKROOM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(raw, "_develop", lambda path, lens, tmp: developed())


@pytest.fixture
def shoot(tmp_path):
    d = tmp_path / "shoot"
    d.mkdir()
    return d


def leftovers(root: Path) -> list[str]:
    return sorted(p.name for p in root.rglob("*") if p.is_file() and (p.name.endswith(".part") or ".json." in p.name
                                                                     or p.name.startswith(".") and p.suffix not in (".jpg", ".json")))


# --- a broken raw -----------------------------------------------------------------------------------------------------

def test_a_broken_raw_says_so_and_leaves_no_half_developed_cache(shoot, tmp_path, monkeypatch):
    def boom(path, lens, tmp):
        (tmp / "plain.tif").write_bytes(b"half")
        raise RuntimeError("darktable render: render failed (invalid image or pipeline)")
    monkeypatch.setattr(raw, "_develop", boom)
    bad = raw_stub(shoot / "bad.ARW")
    with pytest.raises(RuntimeError, match="render failed"):
        raw.open_photo(bad)
    cache = tmp_path / "cache"
    assert not [d for d in cache.iterdir() if d.is_dir() and d.name != "dtconfig"], "an empty cache folder was left behind"
    # a second try develops again instead of finding a cache that claims success
    monkeypatch.setattr(raw, "_develop", lambda path, lens, tmp: developed())
    assert raw.open_photo(bad).size == (144, 96)


def test_an_edit_of_a_raw_that_will_not_open_is_still_readable_and_listed(shoot, monkeypatch):
    src = raw_stub(shoot / "a.ARW")
    f = book.start(src, recipe=put(Recipe(), {"exposure": 0.5}))
    monkeypatch.setattr(raw, "_develop", lambda *a: (_ for _ in ()).throw(RuntimeError("darktable stopped")))
    assert book.read(f).recipe.get("exposure") == 0.5 and book.edits(src) == [f]
    with pytest.raises(RuntimeError, match="darktable stopped"):
        export.prime(engine.Session(raw.open_photo(src)), f)
    assert not (shoot / "primes").exists()


@pytest.mark.skipif(not (raw.dt_root() / "usr/bin/darktable-mcp").exists(), reason="darktable is not installed")
def test_real_darktable_refuses_a_file_that_is_not_a_raw(shoot, monkeypatch):
    monkeypatch.undo()  # the real developer
    monkeypatch.setenv("WONHEE_DARKROOM_CACHE", str(shoot.parent / "cache2"))
    with pytest.raises(RuntimeError, match="darktable"):
        raw.open_photo(raw_stub(shoot / "junk.ARW"))


def test_an_empty_or_cut_off_jpeg_is_an_error_not_a_crash(shoot):
    (shoot / "empty.jpg").write_bytes(b"")
    cut = jpeg(shoot / "cut.jpg")
    cut.write_bytes(cut.read_bytes()[:300])
    for p in ("empty.jpg", "cut.jpg"):
        with pytest.raises((OSError, ValueError, RuntimeError)):
            raw.open_photo(shoot / p)


def test_not_a_photo_is_refused_by_name(shoot):
    (shoot / "notes.txt").write_text("hi")
    with pytest.raises(ValueError, match="not a photo"):
        raw.open_photo(shoot / "notes.txt")
    with pytest.raises(FileNotFoundError):
        raw.open_photo(shoot / "gone.jpg")


# --- a full disk ------------------------------------------------------------------------------------------------------

def full_disk(monkeypatch, after: int = 0):
    """Writes fail with ENOSPC once `after` writes to a new file have gone through."""
    real, n = Path.write_bytes, [0]

    def wb(self, data):
        n[0] += 1
        if n[0] > after:
            real(self, data[: len(data) // 3])  # a partial file, as a real full disk leaves
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, data)
    monkeypatch.setattr(Path, "write_bytes", wb)


def test_a_full_disk_during_export_keeps_the_old_prime_and_leaves_no_scraps(shoot, monkeypatch):
    src = jpeg(shoot / "a.jpg")
    s = engine.Session(raw.open_photo(src))
    f = book.start(src)
    first = export.prime(s, f)
    old = (shoot / "primes" / "a--main.jpg").read_bytes()
    e = book.read(f)
    book.save(f, e.model_copy(update={"recipe": put(Recipe(), {"exposure": 1.0})}), "person", e.rev)
    full_disk(monkeypatch)
    with pytest.raises(OSError, match="No space"):
        export.prime(s, f)
    monkeypatch.undo()
    assert (shoot / "primes" / "a--main.jpg").read_bytes() == old, "the earlier prime must survive"
    assert book.read(f).outputs[0].sha256 == first.sha256
    assert leftovers(shoot) == []
    # and once there is room, the same call works and the new prime replaces the old one
    export.prime(s, f)
    assert (shoot / "primes" / "a--main.jpg").read_bytes() != old
    assert export.stale(book.read(f)) == []


def test_a_full_disk_during_save_keeps_the_edit_and_the_undo_log_in_step(shoot, monkeypatch):
    f = book.start(jpeg(shoot / "a.jpg"))
    e = book.read(f)
    real = Path.write_text

    def wt(self, data, *a, **k):
        if self.name.startswith(".a.jpg--main.json"):
            real(self, data[:10], *a, **k)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, data, *a, **k)
    monkeypatch.setattr(Path, "write_text", wt)
    with pytest.raises(OSError, match="No space"):
        book.save(f, e.model_copy(update={"recipe": put(Recipe(), {"exposure": 1})}), "person", 1)
    monkeypatch.undo()
    assert book.read(f).rev == 1 and book.read(f).recipe.get("exposure") == 0
    assert [h["rev"] for h in book.history(f)] == [1], "the log must not hold a version the edit never got"
    assert leftovers(shoot) == []
    assert book.save(f, e.model_copy(update={"recipe": put(Recipe(), {"exposure": 1})}), "person", 1).rev == 2
    assert [h["rev"] for h in book.history(f)] == [1, 2]


def test_a_full_disk_while_developing_does_not_poison_the_cache(shoot, tmp_path, monkeypatch):
    src = jpeg(shoot / "a.jpg")
    real = raw.np.save

    def sv(f, a, *k, **kw):
        real(f, a[:2], *k, **kw)
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(raw.np, "save", sv)
    with pytest.raises(OSError):
        raw.open_photo(src)
    monkeypatch.undo()
    assert raw.open_photo(src).size == (144, 96)


# --- never a file that is not ours -----------------------------------------------------------------------------------

def test_an_output_somebody_else_made_or_changed_is_not_overwritten(shoot):
    src = jpeg(shoot / "a.jpg")
    s = engine.Session(raw.open_photo(src))
    f = book.start(src)
    (shoot / "primes").mkdir()
    (shoot / "primes" / "a--main.jpg").write_bytes(b"theirs")
    with pytest.raises(FileExistsError, match="stays"):
        export.prime(s, f)
    assert (shoot / "primes" / "a--main.jpg").read_bytes() == b"theirs"
    (shoot / "primes" / "a--main.jpg").unlink()
    export.prime(s, f)
    (shoot / "primes" / "a--main.jpg").write_bytes(b"touched up in another app")
    e = book.read(f)
    book.save(f, e.model_copy(update={"recipe": put(Recipe(), {"exposure": 1})}), "person", e.rev)
    with pytest.raises(FileExistsError):
        export.prime(s, f)
    assert (shoot / "primes" / "a--main.jpg").read_bytes() == b"touched up in another app"


def test_crops_of_a_name_that_does_not_exist_are_refused(shoot):
    src = jpeg(shoot / "a.jpg")
    f = book.start(src)
    with pytest.raises(ValueError, match="no crop called nope; have none"):
        export.crops(engine.Session(raw.open_photo(src)), f, ["nope"])


# --- two at once ------------------------------------------------------------------------------------------------------

def _race(args):
    edit, i = args
    from wonhee.darkroom import book as b
    from wonhee.darkroom.recipe import Recipe as R, put as p
    _GO.wait(10)
    e = b.read(Path(edit))
    try:
        b.save(Path(edit), e.model_copy(update={"recipe": p(R(), {"exposure": 0.1 * (i + 1)})}), "agent", 1, f"p{i}")
        return "won"
    except b.Conflict:
        return "lost"


def _patient(args):
    edit, i = args
    from wonhee.darkroom import book as b
    from wonhee.darkroom.recipe import Recipe as R, put as p
    _GO.wait(10)
    for _ in range(100):  # what a careful tool does: load again and retry
        e = b.read(Path(edit))
        try:
            b.save(Path(edit), e.model_copy(update={"recipe": p(R(), {"exposure": 0.01 * (i + 1)})}), "agent", e.rev, f"p{i}")
            return i
        except b.Conflict:
            continue
    return None


def _outputs(args):
    edit, name = args
    from wonhee.darkroom import book as b
    _GO.wait(10)
    b.add_output(Path(edit), b.Output(kind="crop", file=f"crops/{name}.jpg", sha256="0" * 64, size=(1, 1), crop=name, rev=1,
                                      look="x", at=b.now()))
    return name


_GO = mp.get_context("fork").Event()  # inherited by the forked workers: they all start together


def _pool(fn, items, n=6):
    _GO.clear()
    with mp.get_context("fork").Pool(n) as pool:
        r = pool.map_async(fn, items)
        _GO.set()
        return r.get(60)


def test_two_processes_saving_from_the_same_version_one_wins_the_rest_are_told(shoot):
    f = book.start(jpeg(shoot / "a.jpg"))
    got = _pool(_race, [(str(f), i) for i in range(6)])
    assert got.count("won") == 1 and got.count("lost") == 5
    assert book.read(f).rev == 2 and [h["rev"] for h in book.history(f)] == [1, 2]


def test_many_careful_processes_each_get_their_own_version(shoot):
    f = book.start(jpeg(shoot / "a.jpg"))
    got = _pool(_patient, [(str(f), i) for i in range(6)])
    assert sorted(got) == list(range(6))
    assert book.read(f).rev == 7
    h = book.history(f)
    assert [x["rev"] for x in h] == list(range(1, 8)) and len({x["why"] for x in h[1:]}) == 6
    assert not (shoot / "edits" / ".a.jpg--main.json").exists()


def test_two_processes_adding_outputs_lose_none(shoot):
    f = book.start(jpeg(shoot / "a.jpg"))
    _pool(_outputs, [(str(f), f"c{i}") for i in range(8)])
    assert sorted(o.crop for o in book.read(f).outputs) == [f"c{i}" for i in range(8)]


def test_two_processes_developing_one_raw_develop_it_once(shoot, tmp_path, monkeypatch):
    src = raw_stub(shoot / "a.ARW")
    calls = tmp_path / "calls"
    calls.mkdir()

    def counted(path, lens, tmp):
        (calls / f"{len(list(calls.iterdir()))}").write_text("x")
        return developed()
    monkeypatch.setattr(raw, "_develop", counted)
    ctx = mp.get_context("fork")
    with ctx.Pool(4) as pool:
        sizes = pool.map(_open_size, [str(src)] * 4)
    assert sizes == [(144, 96)] * 4 and len(list(calls.iterdir())) == 1


def _open_size(p):
    from wonhee.darkroom import raw as r
    return r.open_photo(Path(p)).size


def test_the_same_edit_name_made_by_two_at_once_is_made_once(shoot):
    src = jpeg(shoot / "a.jpg")
    got = _pool(_start, [(str(src), i) for i in range(4)], 4)
    assert sorted(got) == ["exists", "exists", "exists", "made"]
    assert book.read(book.path_of(src)).rev == 1


def _start(args):
    photo, i = args
    from wonhee.darkroom import book as b
    _GO.wait(10)
    try:
        b.start(Path(photo), "main", by="agent")
        return "made"
    except FileExistsError:
        return "exists"
