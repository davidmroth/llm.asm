"""Compare framed worker input with the local Flash Next tokenizer and template."""
import json
import os
from pathlib import Path
import sys

import jinja2
from tokenizers import Tokenizer

root = Path(os.environ["FLASH_NEXT_TOKENIZER_DIR"])
tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
source = (root / "chat_template.jinja").read_text()
# Generation spans only mark training labels, not prompt text.
template = env.from_string(source.replace("{%- generation %}", "").replace("{%- endgeneration %}", ""))

for body, data in json.load(sys.stdin):
    for msg in body["messages"]:
        for call in msg.get("tool_calls", []):
            fn = call["function"]
            fn["arguments"] = json.loads(fn["arguments"])
    prompt = template.render(**body, add_generation_prompt=True)
    expected = tokenizer.encode(prompt, add_special_tokens=False).ids
    frames = bytes(data)
    actual = []
    while frames:
        word = int.from_bytes(frames[:4], "little")
        frames = frames[4:]
        if word == 0:
            assert not frames
            break
        if word & 0x80000000:
            actual.append(word & 0x7fffffff)
        else:
            text = frames[:word].decode()
            frames = frames[word:]
            actual.extend(tokenizer.encode(text, add_special_tokens=False).ids)
    assert actual == expected, (body, actual, expected)
