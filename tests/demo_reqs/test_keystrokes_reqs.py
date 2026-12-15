import statistics

import pytest

from wonhee.demo.keystrokes import NEIGHBORS, Key, plan_typing, replay, typing_duration

PROSE = ("The quick brown fox jumps over the lazy dog. Then it sat down for a while and looked around the field! "
         "Nobody came by, so it wrote a short note about the morning and the weather. Was that strange? Not really, "
         "since foxes like quiet places, warm sun and a good view of the river below the hill.")
ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]


def lenient_neighbors():
    pos = {c: (r, i + 0.4 * r) for r, row in enumerate(ROWS) for i, c in enumerate(row)}
    nb = {c: set() for c in pos}
    for a, (ra, xa) in pos.items():
        for b, (rb, xb) in pos.items():
            if a != b and abs(ra - rb) <= 1 and abs(xa - xb) <= 1.3:
                nb[a].add(b)
    return nb


LN = lenient_neighbors()


def gaps(ks):
    return [b.t - a.t for a, b in zip(ks, ks[1:])]


def test_K1_roundtrip_many():
    texts = [PROSE, "", "a", "  spaced  out  ", "Line one\nLine two\n\nEnd.", "café naïve über 東京 123-456 #tag @x!",
             "AAAA BBBB", "x" * 50]
    for t in texts:
        for seed in range(6):
            for r in (0, 0.05, 0.3):
                assert replay(plan_typing(t, seed=seed, typo_rate=r)) == t, (t, seed, r)
    assert plan_typing("") == []


def test_K1_replay_rules():
    assert replay([Key(0, "a"), Key(1, "Backspace"), Key(2, "Backspace"), Key(3, "b"), Key(4, "Enter")]) == "b\n"
    ks = plan_typing("a\nb", typo_rate=0)
    assert [k.key for k in ks] == ["a", "Enter", "b"]


def test_K2_timing():
    for seed in range(5):
        ks = plan_typing(PROSE, seed=seed, typo_rate=0.1, start=1.5)
        assert ks[0].t >= 1.5
        assert all(g >= 0.03 - 1e-12 for g in gaps(ks))
        assert all(g > 0 for g in gaps(ks))


def test_K2_typing_duration():
    assert typing_duration([]) == 0 and typing_duration([Key(2, "a")]) == 0
    ks = plan_typing("hello", typo_rate=0)
    assert typing_duration(ks) == pytest.approx(ks[-1].t - ks[0].t)


def test_K3_speed():
    for wpm in (40, 70, 110):
        for seed in range(3):
            ks = plan_typing(PROSE, wpm=wpm, seed=seed, typo_rate=0)
            rate = (len(PROSE) - 1) / typing_duration(ks)
            target = wpm * 5 / 60
            assert 0.8 * target <= rate <= 1.2 * target, (wpm, seed, rate / target)


def test_K4_rhythm():
    for seed in range(4):
        ks = plan_typing(PROSE, seed=seed, typo_rate=0)
        g = gaps(ks)
        cv = statistics.pstdev(g) / statistics.mean(g)
        assert 0.2 <= cv <= 0.8, cv
        word_start, inside, sentence = [], [], []
        for i in range(1, len(PROSE)):
            prev, cur = PROSE[i - 1], PROSE[i]
            if prev == " " and cur.isalpha():
                word_start.append(g[i - 1])
                if i >= 2 and PROSE[i - 2] in ".!?":
                    sentence.append(g[i - 1])
            elif prev.isalpha() and cur.isalpha():
                inside.append(g[i - 1])
        assert statistics.mean(word_start) > statistics.mean(inside)
        assert min(sentence) >= 0.3
        assert statistics.mean(sentence) >= 1.5 * statistics.median(g)


def test_K4_not_periodic():
    ks = plan_typing("a" * 120, seed=3, typo_rate=0)
    g = [round(x, 6) for x in gaps(ks)]
    assert len(set(g)) > len(g) // 2


def _episodes(text, ks):
    """Walk the plan against the text; yield (intended, wrong, extra_typed, notice_gap, bs_gaps)."""
    out, typed, i, eps = [], "", 0, []
    keys = list(ks)
    j = 0
    while j < len(keys):
        k = keys[j]
        if k.key == "Backspace":
            # find start of this backspace run
            run = [k]
            while j + 1 < len(keys) and keys[j + 1].key == "Backspace":
                j += 1
                run.append(keys[j])
            pre = keys[j - len(run)]
            notice = run[0].t - pre.t
            n = len(run)
            wrong_pos = len(typed) - n
            intended = text[wrong_pos]
            wrong = typed[wrong_pos]
            eps.append((intended, wrong, n - 1, notice, gaps(run)))
            typed = typed[:-n]
        else:
            typed += "\n" if k.key == "Enter" else k.key
        j += 1
    return eps


def test_K5_typos_are_neighbors_and_fixed_politely():
    total = 0
    for seed in range(8):
        ks = plan_typing(PROSE, seed=seed, typo_rate=0.08)
        for intended, wrong, extra, notice, bsg in _episodes(PROSE, ks):
            total += 1
            assert intended.isascii() and intended.isalpha()
            assert wrong.lower() in LN[intended.lower()], (intended, wrong)
            assert wrong.isupper() == intended.isupper()
            assert 0 <= extra <= 3
            assert notice >= 0.25
            assert all(0.05 - 1e-9 <= x <= 0.2 + 1e-9 for x in bsg)
    assert total > 10


def test_K5_typo_counts():
    letters_text = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor " * 20)
    n_letters = sum(c.isalpha() for c in letters_text)
    assert 900 <= n_letters <= 1300
    for seed in range(3):
        ks = plan_typing(letters_text, seed=seed, typo_rate=0.05)
        eps = _episodes(letters_text, ks)
        scale = 1000 / n_letters
        assert 25 <= len(eps) * scale <= 100, len(eps)
    assert not any(k.key == "Backspace" for k in plan_typing(letters_text, typo_rate=0))


def test_K5_no_typos_on_non_letters():
    t = "1234567890 ,.;:!? 09-87 " * 10
    for seed in range(5):
        assert not any(k.key == "Backspace" for k in plan_typing(t, seed=seed, typo_rate=0.5))


def test_K5_no_extra_past_enter_or_end():
    t = "ab\ncd\nef"
    for seed in range(40):
        ks = plan_typing(t, seed=seed, typo_rate=0.6)
        assert replay(ks) == t
        typed = ""
        for k in ks:
            if k.key == "Backspace":
                assert not typed.endswith("\n")
                typed = typed[:-1]
            else:
                typed += "\n" if k.key == "Enter" else k.key
            assert len(typed) <= len(t) + 1


def test_K6_neighbors():
    assert set(NEIGHBORS) >= set("abcdefghijklmnopqrstuvwxyz")
    for c, ns in NEIGHBORS.items():
        assert c not in ns
        for n in ns:
            assert c in NEIGHBORS[n], (c, n)
            assert n in LN[c], (c, n)
        assert len(ns) >= 2
    assert set("dgrtcv") <= set(NEIGHBORS["f"])
    assert set("wa") <= set(NEIGHBORS["q"])


def test_K7_determinism():
    a = plan_typing(PROSE, seed=9, typo_rate=0.05)
    assert a == plan_typing(PROSE, seed=9, typo_rate=0.05)
    b = plan_typing(PROSE, seed=10, typo_rate=0.05)
    assert [k.t for k in a] != [k.t for k in b]
