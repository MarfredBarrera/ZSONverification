"""Disable transparent huge pages in every Python process (and its children): huge-page compaction stalls on the
shared host trigger systemd-oomd kills."""
import ctypes
import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
PR_SET_THP_DISABLE = 41
if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0:
    print(f"sitecustomize: PR_SET_THP_DISABLE failed (errno {ctypes.get_errno()})", flush=True)
