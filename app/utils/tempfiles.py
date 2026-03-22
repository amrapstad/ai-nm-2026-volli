import tempfile
import os
from contextlib import contextmanager

@contextmanager
def managed_tempfile(suffix=""):
    """Context manager for temporary files that auto-cleans up."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        os.close(fd)
        yield path
    finally:
        if os.path.exists(path):
            os.remove(path)
