"""Exercise the encoder and Q4W3 worker sequentially on a single GPU."""

import argparse
import re
import struct
import subprocess


def word(value):
    return struct.pack("<I", value)


def token(value):
    return word(value | 0x80000000)


def text(value):
    data = value.encode()
    return word(len(data)) + data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("weights")
    args = parser.parse_args()
    cases = [("red", b"\xff\0\0"), ("blue", b"\0\0\xff"), ("green", b"\0\xff\0")]
    images = b"".join(word(256) * 2 + color * 65536 for _, color in cases)
    result = subprocess.run(["build/qwen4-vision", args.weights], input=images,
                            stdout=subprocess.PIPE, check=True, timeout=180)
    size = 64 * 2048 * 2
    if len(result.stdout) != size * len(cases):
        raise ValueError(f"Unexpected encoder byte count: {len(result.stdout)}")
    prompt = (token(248045) + text("user\n") + token(248053) + token(248056) * 64
              + token(248054) + text("What color is this image? Reply with one word.")
              + token(248046) + text("\n") + token(248045) + text("assistant\n")
              + token(248068) + token(248069) + word(0))
    with subprocess.Popen(["build/qwen4-worker", args.model, args.model + ".ple.bin"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        def read_word():
            return struct.unpack("<I", worker.stdout.read(4))[0]

        if worker.stdout.read(4) != b"Q4W3" or not read_word():
            raise ValueError("Worker startup failed")
        for i, (expected, _) in enumerate(cases):
            rows = result.stdout[i * size:(i + 1) * size]
            worker.stdin.write(word(0xc0000008) + prompt + word(1) + word(8) * 2 + rows)
            worker.stdin.flush()
            if not read_word() or read_word():
                raise ValueError("Image request rejected or prefix reused")
            answer = bytearray()
            count = 0
            while count < 8:
                worker.stdin.write(word(1))
                worker.stdin.flush()
                length = read_word()
                if length == 0:
                    break
                if length == 0xffffffff:
                    continue
                answer.extend(worker.stdout.read(length - 1))
                count += 1
            else:
                worker.stdin.write(word(0))
                worker.stdin.flush()
            print(expected, answer, flush=True)
            colors = re.findall(rb"\b(?:red|blue|green)\b", answer.lower())
            if colors != [expected.encode()]:
                raise AssertionError(f"Expected {expected}, got {answer!r}")


if __name__ == "__main__":
    main()
