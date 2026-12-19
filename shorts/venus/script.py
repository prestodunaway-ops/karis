"""Narration: (scene, text) with | marking clause breaks for caption timing.
No outro: it ends on the punchline so the Short loops straight back to the hook."""
LINES = [
    ("hook",   "There's a planet next door | where a single day | lasts longer than its year."),
    ("spin",   "Venus spins so slowly, | and backwards, | that the Sun rises in the west."),
    ("clouds", "Its sky is a thick ocean | of sulfuric acid clouds."),
    ("heat",   "Underneath, the ground is four hundred sixty degrees Celsius, | hot enough to melt lead. | Hotter than Mercury."),
    ("crush",  "The air is so thick, | standing there would feel like being | nine hundred meters underwater."),
    ("probe",  "The longest any spacecraft has survived down there? | About two hours."),
    ("twin",   "And yet, | we call it Earth's twin."),
]
# lightning flash times, seconds after the start of the clouds scene
FLASH = {"clouds": [0.6, 1.5, 2.3, 2.9, 3.4], "dark": []}
