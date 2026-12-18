"""Text prompts for CLIP zero-shot labelling (four wordings per class).

Defined once here so the extraction script (which embeds them) and the
notebook (which scores frames against them) always use the same strings.
"""

PROMPTS = {
    "good": [
        "a photo of a dancer standing with upright posture",
        "a dancer with a tall straight spine and relaxed shoulders",
        "a tango dancer in good posture",
        "a person standing up straight with their chest lifted",
    ],
    "arch": [
        "a dancer arching her lower back",
        "a photo of a dancer leaning back with an arched spine",
        "a tango dancer with a hollow back and hips pushed back",
        "a person bending backwards with an arched back",
    ],
    "slouch": [
        "a dancer slouching forward with rounded shoulders",
        "a photo of a dancer hunched over",
        "a tango dancer leaning forward with a rounded back",
        "a person slouching with their head forward",
    ],
}
