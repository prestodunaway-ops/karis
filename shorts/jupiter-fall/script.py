"""Narration: (scene, text) with | marking clause breaks for caption timing."""
LINES = [
    ("hook",   "This is Jupiter. | There's no ground to land on. | So what happens | if you jump in?"),
    ("entry",  "Jupiter's gravity pulls you in | at over a hundred thousand miles an hour. | You hit the atmosphere | as a fireball."),
    ("clouds", "Say your suit survives. | You plunge through clouds of ammonia ice, | winds of four hundred miles an hour, | and lightning stronger than anything on Earth."),
    ("dark",   "Then the light disappears. | The pressure crushes harder | than the deepest ocean."),
    ("metal",  "Thousands of miles down, | hydrogen turns into liquid metal, | hotter than the surface of the Sun."),
    ("bottom", "And you never hit the ground. | Because there isn't one."),
    ("outro",  "Follow for more. | Would you jump?"),
]
# lightning flash times, seconds after the start of the clouds and dark scenes (shared by render and music)
FLASH = {"clouds": [1.0, 2.5, 3.7, 4.8, 5.7, 6.1, 6.6, 7.2, 7.6], "dark": [1.1, 3.3]}
