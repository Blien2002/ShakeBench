"""Atomic result files and writer exclusion for resumable evaluations."""

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from shakebench.utils.core.artifacts import json_ready


def write_result(path, payload, *, exclusive=False):
    """Replace a checkpoint only after its complete JSON has reached disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(json_ready(payload), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


@contextmanager
def checkpoint_lock(output):
    """Exclude a second writer, including a second --resume, without stale PID locks."""
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the inode after release; unlinking it would permit two independent locks.
    with (output.parent / f".{output.name}.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            acquire = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            acquire = lambda: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(stream, fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as exc:
            raise RuntimeError(f"cannot acquire checkpoint writer lock for {output}: {exc}") from exc
        try:
            yield
        finally:
            release()
