"""Compare the four prefill residual stops against the serial pass.

Each dump is a 32-byte little-endian header followed by FP32 rows:

    magic, tag, n_tokens, row_floats, split_layer, start_pos, reserved, reserved

Stop 1 compares win0-split with serial-split rows 0-31.
Stop 2 compares win0-final with serial-final rows 0-31.
Stop 3 compares win1-split with serial-split rows 32-63.
Stop 4 compares win1-final with serial-final rows 32-63.
The first stop whose rows differ is the one to fix.
"""

import array
import struct
import sys
import tempfile
from pathlib import Path

MAGIC = 0x31524650
HEADER = struct.Struct("<8I")
STOPS = (
    ("stop 1 window 0 at the split", "pf-serial-split.bin", "pf-win0-split.bin", 0),
    ("stop 2 window 0 after the last layer", "pf-serial-final.bin", "pf-win0-final.bin", 0),
    ("stop 3 window 1 at the split", "pf-serial-split.bin", "pf-win1-split.bin", 32),
    ("stop 4 window 1 after the last layer", "pf-serial-final.bin", "pf-win1-final.bin", 32),
)


def load_dump(path):
    data = Path(path).read_bytes()
    if len(data) < HEADER.size:
        raise SystemExit(f"{path}: header is short")
    magic, tag, n_tokens, row_floats, split_layer, start_pos, lin_base, full_base = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise SystemExit(f"{path}: bad magic {magic:#x}")
    payload = n_tokens * row_floats * 4
    if len(data) != HEADER.size + payload:
        raise SystemExit(f"{path}: {len(data)} bytes, expected {HEADER.size + payload}")
    values = array.array("f")
    values.frombytes(data[HEADER.size:])
    if sys.byteorder != "little":
        values.byteswap()
    return {
        "tag": tag,
        "n": n_tokens,
        "row": row_floats,
        "split": split_layer,
        "start": start_pos,
        "lin": lin_base,
        "full": full_base,
        "values": values,
    }


def compare_slice(serial, window, serial_offset):
    if serial["row"] != window["row"]:
        raise SystemExit(
            f"row width {serial['row']} != {window['row']}"
        )
    count = window["n"]
    if serial_offset + count > serial["n"]:
        raise SystemExit(
            f"serial has {serial['n']} rows, need {serial_offset + count}"
        )
    row_floats = serial["row"]
    worst = 0.0
    first = None
    for token in range(count):
        base_s = (serial_offset + token) * row_floats
        base_w = token * row_floats
        row_worst = 0.0
        serial_values = serial["values"]
        window_values = window["values"]
        for lane in range(row_floats):
            delta = abs(serial_values[base_s + lane] - window_values[base_w + lane])
            if delta > row_worst:
                row_worst = delta
        if row_worst > worst:
            worst = row_worst
        if first is None and row_worst != 0.0:
            first = token
    return worst, first


def report(directory):
    root = Path(directory)
    lines = []
    first_failure = None
    for name, serial_name, window_name, offset in STOPS:
        serial_path = root / serial_name
        window_path = root / window_name
        if not serial_path.exists() or not window_path.exists():
            missing = serial_name if not serial_path.exists() else window_name
            lines.append(f"{name}: missing {missing}")
            if first_failure is None:
                first_failure = name
            continue
        serial = load_dump(serial_path)
        window = load_dump(window_path)
        worst, first = compare_slice(serial, window, offset)
        if first is None:
            lines.append(
                f"{name}: match ({window['n']} rows, {window['row']} floats,"
                f" split {window['split']}, start {window['start']},"
                f" lin {window['lin']}, full {window['full']})"
            )
            continue
        lines.append(
            f"{name}: differ max_abs={worst:.8g} first_window_row={first}"
            f" serial_row={offset + first} split={serial['split']}"
            f" lin {window['lin']} full {window['full']}"
        )
        if first_failure is None:
            first_failure = name
    if first_failure is None:
        lines.append("first difference: none")
    else:
        lines.append(f"first difference: {first_failure}")
    return "\n".join(lines) + "\n", first_failure is None


def write_dump(path, tag, rows, split_layer=24, start_pos=0):
    n_tokens = len(rows)
    row_floats = len(rows[0])
    values = array.array("f", (lane for row in rows for lane in row))
    header = HEADER.pack(MAGIC, tag, n_tokens, row_floats, split_layer, start_pos, 0, 0)
    path.write_bytes(header + values.tobytes())


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        serial_split = [[float(token), 0.0] for token in range(64)]
        serial_final = [[float(token), 1.0] for token in range(64)]
        win0_final = [row[:] for row in serial_final[:32]]
        win0_final[0][1] = 9.0
        write_dump(root / "pf-serial-split.bin", 0, serial_split)
        write_dump(root / "pf-serial-final.bin", 1, serial_final)
        write_dump(root / "pf-win0-split.bin", 2, serial_split[:32], start_pos=0)
        write_dump(root / "pf-win0-final.bin", 3, win0_final, start_pos=0)
        write_dump(root / "pf-win1-split.bin", 4, serial_split[32:], start_pos=32)
        write_dump(root / "pf-win1-final.bin", 5, serial_final[32:], start_pos=32)
        text, ok = report(root)
        if ok or "first difference: stop 2 " not in text:
            raise SystemExit(text)
        if "first_window_row=0" not in text or "serial_row=0" not in text:
            raise SystemExit(text)
    print("compare_prefill_residual self-test passed")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        self_test()
        return
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <dump-dir> | --self-test")
    text, ok = report(sys.argv[1])
    sys.stdout.write(text)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
