from wonhee.art.effects.proj_wordle_blocks import proj_wordle_blocks  # noqa: F401
from wonhee.art.effects.proj_wordle_duel import real_game


def test_real_game_all_green_last():
    g = real_game(["PRIDE", "CHASE", "SHARE"])
    assert g[-1][1] == (2, 2, 2, 2, 2)
