"""Run from 06-qwen4-cuda with model, PLE table and a long UTF-8 document."""

import argparse
from pathlib import Path
import re
import subprocess
import tempfile


def check_answer(output, expected, minimum):
    result = re.search(r"(\d+) prompt tokens \([^\n]* ms\)\n(.*?)\nDecode speed:",
                       output, re.DOTALL)
    if not result:
        raise AssertionError("Missing prefill or decode report")
    if int(result[1]) < minimum:
        raise AssertionError(f"Only {result[1]} tokens; need at least {minimum}")
    if result[2].strip() != expected:
        raise AssertionError(f"Expected {expected}, got {result[2]!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("ple")
    parser.add_argument("document", type=Path)
    parser.add_argument("--minimum", type=int, choices=(16384, 50000, 100000), default=16384)
    args = parser.parse_args()
    text = args.document.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "prompt.txt"
        for fraction, code in [(0, "573192"), (0.5, "284635"), (0.95, "817346")]:
            offset = int(len(text) * fraction)
            prompt = (text[:offset] + f"\nThe archive number for Lake Alder is {code}.\n"
                      + text[offset:] + "\nWhat is the archive number for Lake Alder? "
                      "Reply with only the six digits.")
            path.write_text(prompt, encoding="utf-8")
            for mode in ([], ["--reference-prefill"]):
                print(f"Position {fraction:.0%}, mode {mode or 'default'}", flush=True)
                run = subprocess.run(
                    ["./build/qwen4-gpu", "-m", args.model, "--ple", args.ple,
                     "-c", "524288", "--prompt-file", str(path), "-n", "16", *mode],
                    check=True, stdout=subprocess.PIPE, encoding="utf-8")
                print(run.stdout)
                check_answer(run.stdout, code, args.minimum)


if __name__ == "__main__":
    main()
