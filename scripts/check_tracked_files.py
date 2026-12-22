"""Check that no game files, local recordings or build products are tracked."""


import re
import subprocess
import sys

FORBIDDEN = [
    (r"^data/priors/", "static prior bundles generated from the game"),
    (r"\.f32$", "binary float32 prior tables"),
    (r"^(game|dist|tools|src|reference|work|\.tools[^/]*)/", "originals and third-party material"),
    (r"(^|/)(build|runs|golden|node_modules)/", "build products, run data, golden runs"),
    (r"\.(so|dylib|dll|exe|dat|sav|o|a)$", "binaries and game data"),
    (r"(^|/)FTL\.amd64$", "the game binary"),
    (r"(^|/)lua/(types|symbols)\.lua$", "tables generated from the game binary"),
    (r"(^|/)lua/stencil_.*\.mask$", "pixel stencils extracted from game images"),
    (r"^data/[^/]+\.json$", "data extracted from the game"),
    (r"\.jsonl\.gz$", "recorded runs"),
]


def main():
    tracked = subprocess.run(["git", "ls-files"], check=True, capture_output=True, text=True).stdout.splitlines()
    problems = [(path, why) for path in tracked for pattern, why in FORBIDDEN if re.search(pattern, path)]
    for path, why in problems:
        print(f"tracked but forbidden: {path} ({why})")
    large = [path for path in tracked if _size(path) > 1_000_000]
    for path in large:
        print(f"tracked file over 1 MB: {path}")
    return 1 if problems or large else 0


def _size(path):
    try:
        with open(path, "rb") as file:
            return len(file.read())
    except FileNotFoundError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
