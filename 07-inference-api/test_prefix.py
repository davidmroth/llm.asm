"""Exercise an idle Qwen API with prefix caching enabled, without other clients."""

import argparse
import json
import os
from time import monotonic
from urllib.request import Request, urlopen


def ask(base, messages, expected):
    headers = {"Content-Type": "application/json"}
    if "API_KEY" in os.environ:
        headers["Authorization"] = "Bearer " + os.environ["API_KEY"]
    body = json.dumps({"model": "qwen4-35b-a3b", "messages": messages,
                       "max_tokens": 24}).encode()
    start = monotonic()
    request = Request(base + "/chat/completions", body, headers)
    with urlopen(request, timeout=90) as response:
        result = json.load(response)
    usage = result["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    answer = result["choices"][0]["message"]["content"].strip()
    print(f"{monotonic()-start:.3f}s: {cached}/{usage['prompt_tokens']} cached, {answer}")
    if answer != expected or not 0 <= cached < usage["prompt_tokens"]:
        raise AssertionError(result)
    return cached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="API base URL ending in /v1")
    base = parser.parse_args().base.rstrip("/")
    filler = "This record is not relevant to the question.\n"
    text = ("Lake Alder has archive number 573192.\n" + filler * 500 +
            "What is the archive number of Lake Alder? Reply with only six digits.")
    messages = [{"role": "user", "content": text}]
    ask(base, messages, "573192")
    reused = ask(base, messages, "573192")
    if not reused:
        raise AssertionError("Identical prompt missed")
    messages.extend([{"role": "assistant", "content": "573192"},
                     {"role": "user", "content": filler * 100 +
                      "Repeat the archive number, digits only."}])
    if ask(base, messages, "573192") != reused:
        raise AssertionError("Appended turn missed the previous checkpoint")
    if ask(base, messages, "573192") <= reused:
        raise AssertionError("Checkpoint did not advance")
    changed = [{"role": "user", "content": text.replace("573192", "246810")}]
    if ask(base, changed, "246810"):
        raise AssertionError("Changed early tokens reused stale state")


if __name__ == "__main__":
    main()
