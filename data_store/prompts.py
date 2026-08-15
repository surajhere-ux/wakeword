"""Guided recording prompts.

Kept free of heavy dependencies on purpose: the collector app a contributor
runs has no PyTorch, no ONNX Runtime and no librosa, and it needs these too.
"""

from __future__ import annotations


def _prompt(text, label, tags=(), seconds=3.0, repeat=1, hint=""):
    return {
        "text": text,
        "label": label,
        "tags": list(tags),
        "seconds": seconds,
        "repeat": repeat,
        "hint": hint,
    }


def build_templates(wake_word: str) -> list[dict]:
    """Prompt sets, written so somebody can follow them with no explanation."""
    w = wake_word.capitalize()

    return [
        {
            "id": "core",
            "name": "Core set",
            "description": "The essential 5 minutes. Do this one first.",
            "recommended": True,
            "prompts": [
                _prompt(f"Say “{w}” normally", "wake_word", (), 2.5, 8,
                        "Normal voice, like you would to a speaker across the room."),
                _prompt(f"Say “{w}” quietly", "wake_word", ("whisper",), 2.5, 4,
                        "Almost a whisper."),
                _prompt(f"Say “{w}” from across the room", "wake_word",
                        ("far_field",), 3.0, 4, "Walk a few metres away first."),
                _prompt(f"Say “{w}” quickly", "wake_word", (), 2.0, 3),
                _prompt(f"Say “{w}” slowly and clearly", "wake_word", (), 3.0, 3),
                _prompt(f"Say a word that rhymes with “{w}”", "hard_negative", (), 2.5, 3,
                        "Near misses are what teach it the difference."),
                _prompt(f"Say “{w}” as part of a longer sentence", "hard_negative", (), 4.0, 2,
                        "For example, a sentence where you are not trying to trigger it."),
                _prompt("Talk about your day", "hard_negative", ("other_speech",), 20.0, 1,
                        "Anything at all, just do not say the wake word."),
                _prompt("Stay silent", "background", ("silence",), 15.0, 1,
                        "Records your room's normal quiet."),
            ],
        },
        {
            "id": "music",
            "name": "Music & TV",
            "description": "Fixes false triggers while music is playing.",
            "recommended": True,
            "prompts": [
                _prompt("Play music, stay silent", "background", ("music",), 60.0, 1,
                        "Normal listening volume. Do not talk."),
                _prompt("Play music louder, stay silent", "background",
                        ("music", "noisy"), 45.0, 1),
                _prompt(f"Say “{w}” over the music", "wake_word",
                        ("music", "noisy"), 3.0, 8,
                        "Keep the music playing. This is the important one."),
                _prompt("Play a video or TV show, stay silent", "background", ("tv",), 60.0, 1),
                _prompt(f"Say “{w}” over the TV", "wake_word", ("tv", "noisy"), 3.0, 6),
                _prompt("Let someone on TV talk, stay silent", "background",
                        ("tv", "other_speech"), 45.0, 1),
            ],
        },
        {
            "id": "environment",
            "name": "Rooms & noise",
            "description": "Kitchen, fan, typing, traffic — wherever you use it.",
            "recommended": False,
            "prompts": [
                _prompt("Run a fan or AC, stay silent", "background", ("noisy",), 30.0, 1),
                _prompt("Type on a keyboard, stay silent", "background", ("noisy",), 20.0, 1),
                _prompt("Kitchen sounds, stay silent", "background", ("noisy",), 30.0, 1),
                _prompt(f"Say “{w}” in the kitchen", "wake_word",
                        ("noisy", "far_field"), 3.0, 5),
                _prompt(f"Say “{w}” with the fan on", "wake_word", ("noisy",), 3.0, 5),
                _prompt("Open a window, stay silent", "background", (), 30.0, 1),
            ],
        },
        {
            "id": "voices",
            "name": "Other people",
            "description": "Everyone in the house should record this one.",
            "recommended": False,
            "prompts": [
                _prompt(f"Say “{w}” normally", "wake_word", (), 2.5, 10),
                _prompt(f"Say “{w}” from far away", "wake_word", ("far_field",), 3.0, 5),
                _prompt("Have a normal conversation", "hard_negative",
                        ("other_speech",), 30.0, 1),
                _prompt("Say random words", "hard_negative", ("other_speech",), 20.0, 1),
            ],
        },
    ]
