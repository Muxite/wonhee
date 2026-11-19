"""picmerge: 2048 with pictures, played by a bot and rendered to video. See docs/plans/2026-11-19-picmerge.md."""
from .policy import Game, play
from .series import Series
from .video import render

__all__ = ["Game", "Series", "play", "render"]
