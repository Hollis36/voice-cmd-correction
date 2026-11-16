"""Word lists used by the correctors.

Copied verbatim from newton-vla-demo/demo_live/voice.py so that this package
runs on its own (pip install) without the Newton demo on the path.
"""
from __future__ import annotations

_PHONETIC_MAP: dict[str, str] = {
    # pick / grab
    "peter": "pick", "pete": "pick", "peak": "pick", "peaked": "pick",
    "pink": "pick", "picked": "pick", "picks": "pick", "pig": "pick",
    "bic": "pick", "bick": "pick", "beak": "pick",
    "grabbed": "grab", "grab": "grab", "crab": "grab",
    "take": "pick", "taken": "pick", "taker": "pick", "taco": "pick",
    "lift": "pick", "left": "pick",
    # place / put
    "placed": "place", "plays": "place", "plates": "place",
    "putt": "put", "puts": "put", "boot": "put", "put": "put",
    "drop": "put", "dropped": "put",
    # stack
    "stuck": "stack", "stick": "stack", "sack": "stack", "stocks": "stack",
    "tack": "stack", "stacker": "stack", "stacked": "stack",
    "tar": "stack", "star": "stack", "start": "stack", "stark": "stack",
    # tower
    "flower": "tower", "power": "tower", "hour": "tower", "toilet": "tower",
    # build
    "built": "build", "bilt": "build", "bill": "build",
    # home
    "homes": "home", "omg": "home", "own": "home",
    # red
    "ride": "red", "read": "red", "dread": "red", "rad": "red",
    "ready": "red", "reddit": "red", "rate": "red", "head": "red",
    # green
    "grain": "green", "grin": "green", "crane": "green", "queen": "green",
    "clean": "green", "scream": "green", "greens": "green",
    # blue
    "blew": "blue", "glue": "blue", "below": "blue", "clue": "blue",
    "flu": "blue", "true": "blue",
    # yellow
    "yelp": "yellow", "yell": "yellow", "mellow": "yellow", "fellow": "yellow",
    "hello": "yellow", "yall": "yellow",
    # glue words
    "block": "block", "blocks": "block", "cube": "block", "cubes": "block",
    "box": "block", "boxes": "block", "brick": "block",
}

_VOCAB: tuple[str, ...] = (
    "pick", "grab", "take", "lift", "get",
    "put", "place", "drop", "set",
    "stack", "tower", "build", "pile",
    "drive", "move", "go", "roll", "travel",
    "left", "right", "forward", "back", "reverse",
    "home", "rest", "reset",
    "red", "green", "blue", "yellow",
    "up", "the", "on", "at", "a", "an", "of", "with", "and",
    "to", "from", "into", "block", "cube", "meter", "meters",
)

_FILLERS: frozenset[str] = frozenset({
    "um", "uh", "uhh", "er", "erm", "ah", "hmm",
    "like", "so", "well", "actually",
})
