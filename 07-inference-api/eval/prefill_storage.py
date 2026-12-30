"""Linux storage counters for the Q4 worker benchmark, outside its timed region."""
import json
from pathlib import Path
import subprocess


def resident_bytes(model):
    """Sample file cache warmth without reading, pinning or dropping model pages."""
    report = subprocess.check_output(
        ["fincore", "--json", "--bytes", "-o", "RES,SIZE", "--", model]
    )
    entry, = json.loads(report)["fincore"]
    if not 0 <= entry["res"] <= entry["size"]:
        raise ValueError(f"invalid model residency: {entry}")
    return entry["res"]


def read_bytes(pid):
    """Physical reads charged to the worker, including asynchronous readahead."""
    with Path(f"/proc/{pid}/io").open() as counters:
        for line in counters:
            name, value = line.split()
            if name == "read_bytes:":
                return int(value)
    raise ValueError(f"no read_bytes counter for worker {pid}")


class PrefillStorage:
    def __init__(self, pid, model):
        self.pid = pid
        self.model = model

    def begin(self):
        self.resident = resident_bytes(self.model)
        self.before = read_bytes(self.pid)

    def finish(self):
        delta = read_bytes(self.pid) - self.before
        if delta < 0:
            raise ValueError(f"worker {self.pid} read counter decreased")
        return {"model_resident_before": self.resident, "prefill_read_bytes": delta}
