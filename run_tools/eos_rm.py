#!/usr/bin/env python3
"""Remove a large folder on EOS without hitting the MGM recursive query limit.

`eos rm -r` runs a server-side `find` with `E2BIG` enforcement (`mgm/proc/user/RmCmd.cc`),
which aborts without deleting anything when a non-admin user's target exceeds the MGM query
limit (default 50,000 directories or 100,000 files in `mgm/XrdMgmOfs/Find.cc`).

This tool splits the deletion into smaller chunks while minimizing the number of requests sent
to the EOS MGM:
- It reads O(1) directory metadata (`eos fileinfo -m`) to avoid descending into subtrees that
  already fit within `--max-files` and `--max-dirs` (defaults: 50,000 files and 10,000
  directories), deleting each chunk server-side with `eos rm -r --no-globbing`.
- If `eos rm -r` still hits the server query limit (`E2BIG`, e.g. lower site limits or lagging
  tree counters), that directory is automatically subdivided.
- Subdirectories and direct files are listed separately through `xrdfs ls` (`ls.skip.files=1`
  and `ls.skip.directories=1`), which have no 50k/100k limit and do not follow symlinks
  (falling back to `eos ls -aF --no-globbing` when a directory path contains `?`). When a
  directory has at most 1,000 direct subdirectories, `xrdfs ls -l` orders them largest-first in
  the same single RPC so the remaining subtree collapses back into one `eos rm -r` as soon as
  it fits within `--max-files` and `--max-dirs`.
- A flat directory with more direct files than one `eos rm -r` allows has its files deleted in
  `xrdfs` batches (single-command fallback for special filenames), collapsing the tail into one
  `eos rm -r` once the remainder fits, then is removed with `rmdir` if still present.
- Overload safety: runs sequentially by default (`--jobs 1`) with an inter-request pause
  (`--delay`, default 0.2 s), automatic adaptive cooldown after slow requests, and escalating
  retry backoff on transient server errors.

Safety and interruption:
- Deletes by default; pass `--dry-run` to inspect metadata and run precondition checks without
  deleting anything.
- Refuses targets shallower than 4 path components (matching EOS's own confirmation guard),
  non-directories (files and symlinks), locked (`z:i` immutable) targets, parents or visited
  subdirectories, and parents whose ACL or sticky bit forbids removing another owner's folder.
- Never follows symlinks inside the tree; symlinks are unlinked like regular files.
- Ctrl-C, Ctrl-Z, SIGTERM and SIGHUP stop cleanly once in-flight requests finish (exit code 3)
  without starting queued work; rerunning the same command resumes from what remains.

Usage:
  eos_rm.py --endpoint URL --path /eos/... [--dry-run] [--jobs N] [--delay S]
            [--max-files N] [--max-dirs N]

Both `--endpoint` (e.g. `root://cmseos.fnal.gov`) and `--path` (`/eos/...`) are required.
Needs the `eos` and `xrdfs` clients and a valid grid proxy; uses only the Python standard
library (Python 3.9+).
"""

import argparse
import json
import math
import os
import posixpath
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

DEFAULT_JOBS = 1
DEFAULT_DELAY = 0.2
DEFAULT_MAX_FILES = 50_000
DEFAULT_MAX_DIRS = 10_000
MIN_PATH_DEPTH = 4

#: maximum direct subdirectories for `xrdfs ls -l` size-sorted listing (avoids heavy server-side
#: per-entry stats on huge fan-out directories)
LS_LONG_MAX_DIRS = 1_000
#: files sent to one multi-argument `xrdfs rm` batch when clearing a huge flat directory
FILE_BATCH_SIZE = 500
#: argv byte cap per multi-argument `xrdfs rm` call (well below OS ARG_MAX)
FILE_BATCH_MAX_BYTES = 128 * 1024

READ_RETRY_DELAYS = (2, 5, 15)
WRITE_RETRY_DELAYS = (5, 15, 30)
PROGRESS_INTERVAL_SECONDS = 5.0

#: adaptive overload cooldown when a request takes longer than expected (scaled by elapsed time)
SLOW_OP_SECONDS = 5.0
SLOW_RM_SECONDS = 15.0
ADAPTIVE_COOLDOWN_FACTOR = 0.25
MAX_ADAPTIVE_DELAY = 15.0

#: XRootD per-request timeouts in seconds (XrdCl default is 1800)
REQUEST_TIMEOUT = {"xrdfs": "120", "eos": "600"}

#: EOS errno values that represent permanent errors rather than transient transport failures
#: (Linux x86_64: EPERM=1, EACCES=13, EBUSY=16, ENOTEMPTY=39, EADDRINUSE=98)
PERMANENT_RM_ERRNOS = frozenset({1, 13, 16, 39, 98})

_PERMANENT_ERROR_PATTERNS = (
    "permission denied",
    "operation not permitted",
    "immutable",
    "rmdir by acl",
    "quota node",
    "read-only",
    "auth failed",
    "no valid proxy",
    "credential",
)

_E2BIG_PATTERNS = (
    "exceeds the configured query limit",
    "too many files/dirs",
    "find results are limited",
)

_XRDFS_BATCH_RESULT = re.compile(r"^rm (.+?) : \[(SUCCESS|ERROR|FATAL)\](.*)$")
_XRDFS_LS_LONG_EXT = re.compile(
    r"^\S+\s+\S+\s+\S+\s+(\d+)\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2} (/.+)$"
)
_XRDFS_LS_LONG_CLASSIC = re.compile(
    r"^\S+\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+(\d+|\?) (/.+)$"
)


class RmError(Exception):
    pass


class Refused(RmError):
    """The target failed a precondition check; nothing was deleted."""


class Interrupted(RmError):
    """Stopped on a signal; rerun the same command to resume."""


def log(msg):
    try:
        print(time.strftime("%H:%M:%S ") + msg, flush=True)
    except OSError:
        # the terminal went away (SIGHUP): keep running until the next clean stop point
        pass


def format_size(num_bytes):
    if num_bytes >= 1e12:
        return f"{num_bytes / 1e12:.2f} TB ({num_bytes / 1e9:.2f} GB)"
    if num_bytes >= 1e9:
        return f"{num_bytes / 1e9:.2f} GB"
    if num_bytes >= 1e6:
        return f"{num_bytes / 1e6:.2f} MB"
    if num_bytes >= 1e3:
        return f"{num_bytes / 1e3:.2f} KB"
    return f"{num_bytes} B"


class StopSignals:
    """SIGINT, SIGTERM, SIGHUP and SIGTSTP ask the tool to stop between waves/batches."""

    SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGTSTP)

    def __init__(self):
        self.received = None

    @property
    def requested(self):
        return self.received is not None

    def __enter__(self):
        self.previous = {}
        for sig in self.SIGNALS:
            if sig == signal.SIGHUP and signal.getsignal(sig) is signal.SIG_IGN:
                continue
            self.previous[sig] = signal.signal(sig, self._handle)
        return self

    def __exit__(self, *exc):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)

    def _handle(self, signum, frame):
        if self.received is not None:
            return
        self.received = signal.Signals(signum).name
        msg = f"{self.received}: stopping after in-flight requests finish\n"
        try:
            os.write(2, msg.encode())
        except OSError:
            pass

    def check(self):
        if self.received:
            raise Interrupted(
                f"stopped on {self.received}; rerun the same command to resume"
            )


class NoStop:
    requested = False

    def check(self):
        pass


# ---------------------------------------------------------------- ACLs


def parse_acl(acl):
    """`[(tag, flags)]` of an EOS ACL, e.g. `[("u:44535", "rwx+d+u"), ("z", "i")]`."""
    rules = []
    for rule in filter(None, acl.split(",")):
        if rule.startswith("z:"):
            rules.append(("z", rule[2:]))
        else:
            tag, _, flags = rule.rpartition(":")
            rules.append((tag, flags))
    return rules


def acl_flags(flags):
    """`[(prefix, letter)]` with prefix '', '!' or '+'; `wo` (write-once) is 'W'."""
    out = []
    prefix = ""
    i = 0
    while i < len(flags):
        c = flags[i]
        if c in "!+":
            prefix = c
        else:
            if c == "w" and flags[i + 1 : i + 2] == "o":
                c = "W"
                i += 1
            out.append((prefix, c))
            prefix = ""
        i += 1
    return out


def is_immutable(acl):
    """True if the ACL makes the directory immutable for everybody (`z:i` without `!i`)."""
    rules = parse_acl(acl)
    zi = any(tag == "z" and ("", "i") in acl_flags(f) for tag, f in rules)
    not_i = any(("!", "i") in acl_flags(f) for _, f in rules)
    return zi and not not_i


def acl_forbids_rmdir_of_other(acl, uid, gid):
    """True if `acl` definitely denies deleting another user's directory (`Remdir.cc:178-186`).

    EOS checks `!d` unless overridden by `+d`. When an `egroup:` rule grants `+d`, membership
    is only known to the server, so this returns False and lets the server decide.
    """
    rules = parse_acl(acl)
    if any(
        tag.startswith("egroup:") and ("+", "d") in acl_flags(f) for tag, f in rules
    ):
        return False
    matching = [f for tag, f in rules if tag in ("z", f"u:{uid}", f"g:{gid}")]
    flags = [fl for f in matching for fl in acl_flags(f)]
    return ("!", "d") in flags and ("+", "d") not in flags


# ---------------------------------------------------------------- EOS metadata


class EntryInfo:
    __slots__ = (
        "path",
        "is_dir",
        "uid",
        "gid",
        "mode",
        "treesize",
        "treecontainers",
        "treefiles",
        "containers",
        "files",
        "attrs",
    )

    def __init__(
        self,
        path,
        is_dir,
        uid=0,
        gid=0,
        mode=0,
        treesize=0,
        treecontainers=0,
        treefiles=0,
        containers=0,
        files=0,
        attrs=None,
    ):
        self.path = path
        self.is_dir = is_dir
        self.uid = uid
        self.gid = gid
        self.mode = mode
        self.treesize = treesize
        self.treecontainers = treecontainers
        self.treefiles = treefiles
        self.containers = containers
        self.files = files
        self.attrs = attrs or {}

    @property
    def acl(self):
        return self.attrs.get("sys.acl", "")


_XATTR_PAIR = re.compile(r"xattrn=(\S+) xattrv=(.*?)(?= xattrn=|$)")


def parse_fileinfo(text):
    """Parse one `eos fileinfo <path> -m` line (`mgm/proc/user/Fileinfo.cc:458,851`)."""
    line = ""
    for candidate in text.splitlines():
        if candidate.startswith("keylength.file="):
            line = candidate
            break
    if not line:
        raise RmError(f"cannot parse eos fileinfo -m output: {text.strip()[:200]}")

    raw = line.encode("utf-8")
    prefix = b"keylength.file="
    sp = raw.find(b" ", len(prefix))
    if sp == -1 or not raw[sp + 1 :].startswith(b"file="):
        raise RmError(f"malformed eos fileinfo -m header: {line[:200]}")
    try:
        path_len = int(raw[len(prefix) : sp])
    except ValueError as e:
        raise RmError(f"malformed keylength.file in: {line[:200]}") from e

    path_start = sp + 1 + len(b"file=")
    path_end = path_start + path_len
    if path_end > len(raw):
        raise RmError(f"truncated file path in eos fileinfo -m: {line[:200]}")
    path = raw[path_start:path_end].decode("utf-8", errors="surrogateescape")
    rest = raw[path_end:].decode("utf-8", errors="surrogateescape").strip()

    xattr_pos = rest.find("xattrn=")
    if xattr_pos != -1:
        core_text = rest[:xattr_pos].strip()
        xattr_text = rest[xattr_pos:]
    else:
        core_text = rest
        xattr_text = ""

    fields = {}
    for token in core_text.split():
        if "=" in token:
            k, v = token.split("=", 1)
            fields[k] = v

    is_dir = "treecontainers" in fields and "container" in fields
    attrs = {}
    if is_dir and xattr_text:
        for m in _XATTR_PAIR.finditer(xattr_text):
            attrs[m.group(1)] = m.group(2).rstrip(" ")

    try:
        mode = int(fields.get("mode", "0"), 8)
        uid = int(fields.get("uid", "0"))
        gid = int(fields.get("gid", "0"))
    except ValueError as e:
        raise RmError(f"malformed uid/gid/mode in eos fileinfo -m: {line[:200]}") from e

    if is_dir:
        try:
            treesize = int(fields.get("treesize", "0"))
            treecontainers = int(fields["treecontainers"])
            treefiles = int(fields.get("treefiles", "0"))
            containers = int(fields["container"])
            files = int(fields.get("files", "0"))
        except ValueError as e:
            raise RmError(
                f"malformed directory counters in eos fileinfo -m: {line[:200]}"
            ) from e
        return EntryInfo(
            path=path.rstrip("/") or "/",
            is_dir=True,
            uid=uid,
            gid=gid,
            mode=mode,
            treesize=treesize,
            treecontainers=treecontainers,
            treefiles=treefiles,
            containers=containers,
            files=files,
            attrs=attrs,
        )

    return EntryInfo(
        path=path.rstrip("/") or "/",
        is_dir=False,
        uid=uid,
        gid=gid,
        mode=mode,
        attrs=attrs,
    )


def _is_xrdfs_batch_safe(path):
    """True if `path` can be passed to multi-argument `xrdfs rm` without ambiguity."""
    if not path or "?" in path or "\n" in path or "\r" in path or " : [" in path:
        return False
    return True


def _chunk_by_count_and_bytes(paths, max_count, max_bytes):
    """Split `paths` into batches bounded by both entry count and UTF-8 argv byte length."""
    batch = []
    batch_bytes = 0
    for p in paths:
        p_bytes = len(p.encode("utf-8", errors="surrogateescape")) + 1
        if batch and (len(batch) >= max_count or batch_bytes + p_bytes > max_bytes):
            yield batch
            batch = []
            batch_bytes = 0
        batch.append(p)
        batch_bytes += p_bytes
    if batch:
        yield batch


def _is_permanent_text(combined):
    low = combined.lower()
    if any(p in low for p in _PERMANENT_ERROR_PATTERNS):
        return True
    if any(
        line.strip().lower().startswith("error: unable to remove")
        for line in combined.splitlines()
    ):
        return True
    return False


def _is_permanent_eos_error(rc, combined):
    return rc in PERMANENT_RM_ERRNOS or _is_permanent_text(combined)


# ---------------------------------------------------------------- EOS client


class EosClient:
    """Thin wrapper over the `eos` and `xrdfs` command-line clients for one MGM."""

    def __init__(self, mgm, stop=None, delay=DEFAULT_DELAY):
        self.mgm = mgm.rstrip("/")
        self.host = self.mgm[len("root://") :]
        self.stop = stop or NoStop()
        self.delay = float(delay)
        self._lock = threading.Lock()
        self._next_allowed = 0.0
        self.request_count = 0

    def _wait_pacing(self):
        if self.delay <= 0:
            return
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_allowed)
            self._next_allowed = slot + self.delay
        wait = slot - now
        if wait > 0:
            self._sleep_retry(wait)

    def _record_cooldown(self, cmd, elapsed):
        if self.delay <= 0:
            return
        is_rm_r = cmd[0] == "eos" and len(cmd) > 3 and cmd[2] == "rm" and cmd[3] == "-r"
        slow_thresh = SLOW_RM_SECONDS if is_rm_r else SLOW_OP_SECONDS
        pause = self.delay
        if elapsed >= slow_thresh:
            adaptive = min(elapsed * ADAPTIVE_COOLDOWN_FACTOR, MAX_ADAPTIVE_DELAY)
            if adaptive > pause:
                pause = adaptive
                if pause >= 2.0:
                    log(
                        f"pausing {pause:.1f} s after {elapsed:.1f} s request "
                        "to avoid server overload"
                    )
        with self._lock:
            self._next_allowed = max(self._next_allowed, time.monotonic() + pause)

    def _run(self, cmd):
        self._wait_pacing()
        with self._lock:
            self.request_count += 1
        start = time.monotonic()
        env = None
        if cmd[0] in REQUEST_TIMEOUT:
            env = dict(os.environ, XRD_REQUESTTIMEOUT=REQUEST_TIMEOUT[cmd[0]])
        try:
            p = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                start_new_session=True,
                env=env,
            )
        except FileNotFoundError as e:
            raise RmError(f"required client '{cmd[0]}' not found in PATH") from e
        elapsed = time.monotonic() - start
        if elapsed > 60:
            log(f"slow: {' '.join(cmd[:4])} took {elapsed:.0f} s")
        self._record_cooldown(cmd, elapsed)
        return p.returncode, p.stdout, p.stderr

    def _sleep_retry(self, delay):
        deadline = time.monotonic() + delay
        while True:
            self.stop.check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.25, remaining))

    def _read(self, cmd, answered_markers=()):
        for attempt, delay in enumerate(READ_RETRY_DELAYS + (None,)):
            self.stop.check()
            rc, out, err = self._run(cmd)
            combined = out + err
            answered = rc == 0 or any(m in combined for m in answered_markers)
            if answered or _is_permanent_text(combined):
                return rc, out, err
            if delay is None or self.stop.requested:
                return rc, out, err
            log(
                f"retrying {' '.join(cmd)} ({attempt + 1}/{len(READ_RETRY_DELAYS)}): "
                f"{(err or out).strip()[:200]}"
            )
            self._sleep_retry(delay)

    def whoami(self):
        rc, out, err = self._read(["eos", self.mgm, "whoami"])
        if rc != 0:
            raise RmError(f"eos whoami failed (rc={rc}): {(err or out).strip()}")
        m = re.search(r"uid=(\d+).*gid=(\d+)", out)
        if not m:
            raise RmError(f"cannot read the EOS identity from: {out.strip()}")
        return int(m.group(1)), int(m.group(2))

    def fileinfo(self, path):
        """`EntryInfo` for `path`, or `None` if it does not exist."""
        rc, out, err = self._read(
            ["eos", self.mgm, "fileinfo", path, "-m"],
            answered_markers=("error: cannot stat", "No such file or directory"),
        )
        combined = out + err
        if rc == 0 and "keylength.file=" in out:
            return parse_fileinfo(out)
        if rc == 2 and "error: cannot stat" in combined:
            return None
        raise RmError(f"eos fileinfo {path} failed (rc={rc}): {(err or out).strip()}")

    def is_symlink(self, path):
        """True if non-directory `path` is a symlink (`Fileinfo.cc:981`).

        Call only on non-directories: `eos -j fileinfo` on a directory traverses its children.
        """
        rc, out, err = self._read(
            ["eos", "-j", self.mgm, "fileinfo", path],
            answered_markers=("error: cannot stat", "No such file or directory"),
        )
        if rc != 0:
            return False
        try:
            data = json.loads(out)
        except ValueError:
            return False
        return bool(data.get("target"))

    def _ls_eos_classified(self, path):
        rc, out, err = self._read(
            ["eos", self.mgm, "ls", "-aF", "--no-globbing", path],
            answered_markers=("No such file or directory", "errc=2"),
        )
        combined = out + err
        if rc == 2 and "no such file or directory" in combined.lower():
            return [], []
        if rc != 0:
            raise RmError(f"eos ls {path} failed (rc={rc}): {(err or out).strip()}")
        dirs, files = [], []
        for raw in out.splitlines():
            if not raw or raw in (".", "..", "./", "../"):
                continue
            if raw.endswith("/"):
                dirs.append(posixpath.join(path, raw[:-1]))
            else:
                files.append(posixpath.join(path, raw))
        return dirs, files

    def _ls_xrdfs(self, path, flag):
        rc, out, err = self._read(
            ["xrdfs", self.host, "ls", f"{path}?{flag}=1"],
            answered_markers=("[3011]", "[3010]", "No such file or directory"),
        )
        combined = out + err
        if rc != 0:
            if "[3011]" in combined or "no such file or directory" in combined.lower():
                return []
            raise RmError(
                f"xrdfs ls {path}?{flag}=1 failed (rc={rc}): {(err or out).strip()}"
            )
        entries = []
        norm_parent = path.rstrip("/")
        prefix = norm_parent + "/"
        for line in out.splitlines():
            p = line.rstrip("/")
            if not p or p == norm_parent:
                continue
            if not p.startswith(prefix) or posixpath.basename(p) in (".", ".."):
                raise RmError(f"unexpected xrdfs ls entry for {path}: {line!r}")
            entries.append(p)
        return entries

    def _ls_xrdfs_long_dirs(self, path):
        rc, out, err = self._read(
            ["xrdfs", self.host, "ls", "-l", f"{path}?ls.skip.files=1"],
            answered_markers=("[3011]", "[3010]", "No such file or directory"),
        )
        combined = out + err
        if rc != 0:
            if "[3011]" in combined or "no such file or directory" in combined.lower():
                return []
            raise RmError(
                f"xrdfs ls -l {path}?ls.skip.files=1 failed (rc={rc}): "
                f"{(err or out).strip()}"
            )
        sized = []
        norm_parent = path.rstrip("/")
        prefix = norm_parent + "/"
        for raw_line in out.splitlines():
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            m = _XRDFS_LS_LONG_EXT.match(line) or _XRDFS_LS_LONG_CLASSIC.match(line)
            if not m:
                raise RmError(f"unexpected xrdfs ls -l entry for {path}: {raw_line!r}")
            size_tok = m.group(1)
            size = 0 if size_tok == "?" else int(size_tok)
            p = m.group(2).rstrip("/")
            if not p or p == norm_parent:
                continue
            if not p.startswith(prefix) or posixpath.basename(p) in (".", ".."):
                raise RmError(f"unexpected xrdfs ls -l entry for {path}: {raw_line!r}")
            sized.append((size, p))
        sized.sort(key=lambda item: (-item[0], item[1]))
        return [p for _, p in sized]

    def list_dirs(self, path, by_size=False):
        """Direct subdirectories of `path` (symlinks excluded)."""
        if "?" in path:
            dirs, _ = self._ls_eos_classified(path)
            return dirs
        if by_size:
            return self._ls_xrdfs_long_dirs(path)
        return self._ls_xrdfs(path, "ls.skip.files")

    def list_files(self, path):
        """Direct files and symlinks of `path` (subdirectories excluded)."""
        if "?" in path:
            _, files = self._ls_eos_classified(path)
            return files
        return self._ls_xrdfs(path, "ls.skip.directories")

    def rm_recursive(self, path):
        """Delete `path` recursively via one server-side `eos rm -r`.

        Returns `"ok"` on success (or if already absent) and `"e2big"` when the MGM rejects
        the tree for exceeding the non-admin query limit. Raises `RmError` on other errors.
        """
        cmd = ["eos", self.mgm, "rm", "-r", "--no-globbing", "--no-confirmation", path]
        for attempt, delay in enumerate(WRITE_RETRY_DELAYS + (None,)):
            self.stop.check()
            rc, out, err = self._run(cmd)
            combined = out + err
            low = combined.lower()
            if rc == 7 or any(p in low for p in _E2BIG_PATTERNS):
                return "e2big"
            if (
                rc == 2
                and "no such file or directory with path" in low
                and "failed to recycle" not in low
            ):
                return "ok"
            has_err_line = any(
                line.strip().lower().startswith("error:")
                for line in combined.splitlines()
            )
            if rc == 0 and not has_err_line:
                return "ok"
            if (
                _is_permanent_eos_error(rc, combined)
                or delay is None
                or self.stop.requested
            ):
                raise RmError(
                    f"eos rm -r {path} failed (rc={rc}): {(err or out).strip()}"
                )
            log(
                f"retrying eos rm -r {path} ({attempt + 1}/{len(WRITE_RETRY_DELAYS)}): "
                f"{(err or out).strip()[:200]}"
            )
            self._sleep_retry(delay)

    def rmdir(self, path):
        """Remove an empty directory. Returns `"ok"` or `"not_empty"`."""
        if "?" in path:
            cmd = ["eos", self.mgm, "rmdir", path]
        else:
            cmd = ["xrdfs", self.host, "rmdir", path]
        for attempt, delay in enumerate(WRITE_RETRY_DELAYS + (None,)):
            self.stop.check()
            rc, out, err = self._run(cmd)
            combined = out + err
            low = combined.lower()
            if rc == 0:
                return "ok"
            if "[3011]" in combined or "no such file or directory" in low:
                return "ok"
            if "directory not empty" in low or (cmd[0] == "eos" and rc == 39):
                return "not_empty"
            permanent = (
                _is_permanent_eos_error(rc, combined)
                if cmd[0] == "eos"
                else _is_permanent_text(combined)
            )
            if permanent or delay is None or self.stop.requested:
                raise RmError(f"rmdir {path} failed (rc={rc}): {(err or out).strip()}")
            log(
                f"retrying rmdir {path} ({attempt + 1}/{len(WRITE_RETRY_DELAYS)}): "
                f"{(err or out).strip()[:200]}"
            )
            self._sleep_retry(delay)

    def rm_file(self, path):
        """Delete one file or symlink (never follows symlinks)."""
        if "?" in path:
            cmd = ["eos", self.mgm, "rm", "--no-globbing", path]
        else:
            cmd = ["xrdfs", self.host, "rm", path]
        for attempt, delay in enumerate(WRITE_RETRY_DELAYS + (None,)):
            self.stop.check()
            rc, out, err = self._run(cmd)
            combined = out + err
            low = combined.lower()
            if rc == 0:
                return
            if "[3011]" in combined or "no such file or directory" in low:
                return
            permanent = (
                _is_permanent_eos_error(rc, combined)
                if cmd[0] == "eos"
                else _is_permanent_text(combined)
            )
            if permanent or delay is None or self.stop.requested:
                raise RmError(f"rm {path} failed (rc={rc}): {(err or out).strip()}")
            log(
                f"retrying rm {path} ({attempt + 1}/{len(WRITE_RETRY_DELAYS)}): "
                f"{(err or out).strip()[:200]}"
            )
            self._sleep_retry(delay)

    def rm_files_batch(self, paths):
        """Delete a batch of files/symlinks via server-first multi-arg `xrdfs rm`."""
        batchable = [p for p in paths if _is_xrdfs_batch_safe(p)]
        special = [p for p in paths if not _is_xrdfs_batch_safe(p)]

        for p in special:
            self.stop.check()
            self.rm_file(p)

        for chunk in _chunk_by_count_and_bytes(
            batchable, FILE_BATCH_SIZE, FILE_BATCH_MAX_BYTES
        ):
            self._rm_xrdfs_chunk(chunk)

    def _rm_xrdfs_chunk(self, chunk):
        remaining = list(chunk)
        stalled = 0
        while remaining:
            self.stop.check()
            rc, out, err = self._run(["xrdfs", self.host, "rm", *remaining])
            statuses = {}
            for line in out.splitlines():
                m = _XRDFS_BATCH_RESULT.match(line.strip())
                if m:
                    statuses[m.group(1)] = (m.group(2), m.group(3).strip())

            next_remaining = []
            last_error = (err or out).strip()[:200]
            for p in remaining:
                st = statuses.get(p)
                if st is None:
                    next_remaining.append(p)
                    continue
                kind, detail = st
                low = detail.lower()
                if (
                    kind == "SUCCESS"
                    or "no such file or directory" in low
                    or "[3011]" in detail
                ):
                    continue
                if (
                    any(pat in low for pat in _PERMANENT_ERROR_PATTERNS)
                    or "is a directory" in low
                ):
                    raise RmError(f"rm {p} failed ({kind}): {detail}")
                last_error = f"{p} ({kind}): {detail}"
                next_remaining.append(p)

            if not next_remaining:
                return
            # multi-arg `xrdfs rm` stops at the first error (including ENOENT on resume),
            # so any progress resets the transient-failure counter and continues immediately
            if len(next_remaining) < len(remaining):
                remaining = next_remaining
                stalled = 0
                continue
            if (
                (not statuses and _is_permanent_text(out + err))
                or stalled >= len(WRITE_RETRY_DELAYS)
                or self.stop.requested
            ):
                raise RmError(
                    f"xrdfs batch rm failed for {len(next_remaining)} file(s), "
                    f"e.g. {next_remaining[0]}: {last_error}"
                )
            delay = WRITE_RETRY_DELAYS[stalled]
            stalled += 1
            log(
                f"retrying batch rm for {len(next_remaining)} file(s) "
                f"({stalled}/{len(WRITE_RETRY_DELAYS)}): {last_error}"
            )
            self._sleep_retry(delay)


# ---------------------------------------------------------------- recursive remover


class Remover:
    def __init__(self, eos, root, uid, gid, max_files, max_dirs, jobs, stop):
        self.eos = eos
        self.root = root
        self.uid = uid
        self.gid = gid
        self.max_files = max_files
        self.max_dirs = max_dirs
        self.jobs = jobs
        self.stop = stop
        self.done_files = 0
        self.done_dirs = 0
        self.done_bytes = 0
        self._last_progress = time.time()

    def _rel(self, path):
        if path == self.root:
            return "."
        return posixpath.relpath(path, self.root)

    def _note_progress(self, label, files=0, dirs=0, size=0, force=False):
        self.done_files += files
        self.done_dirs += dirs
        self.done_bytes += size
        now = time.time()
        if (
            force
            or files >= 100
            or (now - self._last_progress) >= PROGRESS_INTERVAL_SECONDS
        ):
            self._last_progress = now
            log(
                f"removed {label} [progress: ~{self.done_files:,} files, "
                f"{self.done_dirs:,} dirs, {format_size(self.done_bytes)}]"
            )

    def _run_pool(self, pool, fn, items):
        self.stop.check()

        def guarded(item):
            self.stop.check()
            return fn(item)

        future_to_idx = {
            pool.submit(guarded, item): idx for idx, item in enumerate(items)
        }
        results = [None] * len(items)
        try:
            for fut in as_completed(future_to_idx):
                results[future_to_idx[fut]] = fut.result()
                if self.stop.requested:
                    for pending in future_to_idx:
                        pending.cancel()
                    self.stop.check()
        except BaseException:
            for fut in future_to_idx:
                fut.cancel()
            raise
        return results

    def _remove_small_dir(self, info):
        """Remove a directory expected to fit under one `eos rm -r`. Returns `'ok'` or `'e2big'`."""
        if info.containers == 0 and info.files == 0:
            if self.eos.rmdir(info.path) == "ok":
                return "ok"
        return self.eos.rm_recursive(info.path)

    def _delete_direct_files(self, pool, path):
        """Delete direct files of `path`. Returns True if `path` itself was also removed."""
        direct_files = self.eos.list_files(path)
        if not direct_files:
            return False
        log(
            f"deleting {len(direct_files):,} direct files in {self._rel(path)} "
            f"in batches of {FILE_BATCH_SIZE}"
        )
        wave_size = 1 if self.jobs == 1 else self.jobs * 4
        batches = list(
            _chunk_by_count_and_bytes(
                direct_files, FILE_BATCH_SIZE, FILE_BATCH_MAX_BYTES
            )
        )
        remaining_files = len(direct_files)
        can_collapse = remaining_files > self.max_files
        deleted_any = False
        for i in range(0, len(batches), wave_size):
            self.stop.check()
            if (
                can_collapse
                and deleted_any
                and remaining_files <= self.max_files
                and remaining_files > FILE_BATCH_SIZE
            ):
                if self.eos.rm_recursive(path) == "ok":
                    self._note_progress(self._rel(path), files=remaining_files, dirs=1)
                    return True
                log(
                    f"continuing batched file deletion in {self._rel(path)} "
                    "(exceeded EOS query limit)"
                )
                can_collapse = False

            wave = batches[i : i + wave_size]
            if len(wave) == 1:
                self.eos.rm_files_batch(wave[0])
            else:
                self._run_pool(pool, self.eos.rm_files_batch, wave)
            count = sum(len(b) for b in wave)
            remaining_files = max(0, remaining_files - count)
            deleted_any = True
            self._note_progress(f"{count:,} files in {self._rel(path)}", files=count)
        return False

    def _try_collapse(self, path, rem_files, rem_dirs, rem_bytes):
        """Remove remaining contents of `path` and `path` itself in one `eos rm -r`."""
        if self.eos.rm_recursive(path) == "ok":
            self._note_progress(
                self._rel(path),
                files=rem_files,
                dirs=rem_dirs + 1,
                size=rem_bytes,
            )
            return True
        log(f"continuing subdivision of {self._rel(path)} (exceeded EOS query limit)")
        return False

    def _delete_dir(self, pool, path, info, force_subdivide=False):
        self.stop.check()
        if info is None:
            info = self.eos.fileinfo(path)
            if info is None:
                return
        if not info.is_dir:
            self.eos.rm_file(path)
            self._note_progress(self._rel(path), files=1)
            return
        if is_immutable(info.acl):
            raise RmError(
                f"{path} is locked (immutable, sys.acl has z:i); unlock it first "
                "with eos_lock.py unlock"
            )

        est_files = max(info.treefiles, info.files)
        est_dirs = max(info.treecontainers, info.containers)
        if (
            not force_subdivide
            and est_files <= self.max_files
            and est_dirs <= self.max_dirs
        ):
            res = self._remove_small_dir(info)
            if res == "ok":
                self._note_progress(
                    self._rel(path),
                    files=est_files,
                    dirs=est_dirs + 1,
                    size=info.treesize,
                )
                return
            log(f"subdividing {self._rel(path)} (exceeded EOS query limit)")
            force_subdivide = True

        # Step 1: delete direct subdirectories in bounded waves, largest-first so the
        # remaining subtree can collapse back into one `eos rm -r` as soon as it fits.
        by_size = 1 < info.containers <= LS_LONG_MAX_DIRS
        subdirs = self.eos.list_dirs(path, by_size=by_size)
        parent_restricts_other = bool(info.mode & 0o1000) or bool(
            info.acl and acl_forbids_rmdir_of_other(info.acl, self.uid, self.gid)
        )
        can_collapse = (not force_subdivide) and (not parent_restricts_other)
        rem_files = est_files
        rem_dirs = est_dirs
        rem_bytes = info.treesize
        deleted_any = False

        wave_size = 1 if self.jobs == 1 else self.jobs * 4
        for i in range(0, len(subdirs), wave_size):
            self.stop.check()
            eff_rem_dirs = max(rem_dirs, len(subdirs) - i)
            if (
                can_collapse
                and deleted_any
                and rem_files <= self.max_files
                and eff_rem_dirs <= self.max_dirs
            ):
                if self._try_collapse(path, rem_files, eff_rem_dirs, rem_bytes):
                    return
                can_collapse = False

            wave = subdirs[i : i + wave_size]
            if len(wave) == 1:
                infos = [self.eos.fileinfo(wave[0])]
            else:
                infos = self._run_pool(pool, self.eos.fileinfo, wave)

            small = []
            large = []
            stray_files = []
            for child_path, ci in zip(wave, infos):
                if ci is None:
                    continue
                if not ci.is_dir:
                    stray_files.append(child_path)
                    continue
                if is_immutable(ci.acl):
                    raise RmError(
                        f"{ci.path} is locked (immutable, sys.acl has z:i); unlock it "
                        "first with eos_lock.py unlock"
                    )
                if ci.uid != self.uid and parent_restricts_other:
                    if info.mode & 0o1000:
                        raise RmError(
                            f"parent directory {path} has the sticky bit set and {ci.path} "
                            f"belongs to uid {ci.uid} (caller uid {self.uid})"
                        )
                    raise RmError(
                        f"parent directory {path} ACL forbids uid {self.uid} from "
                        f"removing directory {ci.path} owned by uid {ci.uid}"
                    )
                c_files = max(ci.treefiles, ci.files)
                c_dirs = max(ci.treecontainers, ci.containers)
                if c_files <= self.max_files and c_dirs <= self.max_dirs:
                    small.append(ci)
                else:
                    large.append((ci, False))

            if stray_files:
                self.eos.rm_files_batch(stray_files)
                self._note_progress(self._rel(path), files=len(stray_files))
                rem_files = max(0, rem_files - len(stray_files))
                deleted_any = True

            if small:
                self.stop.check()
                if len(small) == 1:
                    outcomes = [self._remove_small_dir(small[0])]
                else:
                    outcomes = self._run_pool(pool, self._remove_small_dir, small)
                for ci, outcome in zip(small, outcomes):
                    if outcome == "ok":
                        c_files = max(ci.treefiles, ci.files)
                        c_dirs = max(ci.treecontainers, ci.containers)
                        self._note_progress(
                            self._rel(ci.path),
                            files=c_files,
                            dirs=c_dirs + 1,
                            size=ci.treesize,
                        )
                        rem_files = max(0, rem_files - c_files)
                        rem_dirs = max(0, rem_dirs - (c_dirs + 1))
                        rem_bytes = max(0, rem_bytes - ci.treesize)
                        deleted_any = True
                    else:
                        log(
                            f"subdividing {self._rel(ci.path)} (exceeded EOS query limit)"
                        )
                        can_collapse = False
                        large.append((ci, True))

            if len(large) > 1:
                large.sort(
                    key=lambda item: (
                        max(item[0].treefiles, item[0].files),
                        item[0].treesize,
                    ),
                    reverse=True,
                )
            for idx_l, (ci, ci_e2big) in enumerate(large):
                rem_after = (len(large) - idx_l) + (len(subdirs) - (i + len(wave)))
                known_large_files = sum(
                    max(c.treefiles, c.files) for c, _ in large[idx_l:]
                )
                known_large_dirs = sum(
                    max(c.treecontainers, c.containers) + 1 for c, _ in large[idx_l:]
                )
                eff_rem_files = max(rem_files, known_large_files)
                eff_rem_dirs = max(rem_dirs, rem_after, known_large_dirs)
                if (
                    can_collapse
                    and deleted_any
                    and eff_rem_files <= self.max_files
                    and eff_rem_dirs <= self.max_dirs
                ):
                    if self._try_collapse(path, eff_rem_files, eff_rem_dirs, rem_bytes):
                        return
                    can_collapse = False
                self._delete_dir(pool, ci.path, ci, force_subdivide=ci_e2big)
                c_files = max(ci.treefiles, ci.files)
                c_dirs = max(ci.treecontainers, ci.containers)
                rem_files = max(0, rem_files - c_files)
                rem_dirs = max(0, rem_dirs - (c_dirs + 1))
                rem_bytes = max(0, rem_bytes - ci.treesize)
                deleted_any = True

        # Step 2: delete remaining direct files and the directory itself
        self.stop.check()
        if not (force_subdivide and not subdirs):
            if info.files == 0:
                if self.eos.rmdir(path) == "ok":
                    self._note_progress(self._rel(path), dirs=1)
                    return
            if info.files <= self.max_files:
                if self.eos.rm_recursive(path) == "ok":
                    self._note_progress(self._rel(path), files=info.files, dirs=1)
                    return
                log(
                    f"deleting direct files in {self._rel(path)} individually "
                    "(exceeded EOS query limit)"
                )

        if self._delete_direct_files(pool, path):
            return
        self.stop.check()
        if self.eos.rmdir(path) != "ok":
            raise RmError(
                f"{path} is still not empty after removing its contents "
                "(concurrent writes or undeletable entries?)"
            )
        self._note_progress(self._rel(path), dirs=1)

    def run(self, root_info):
        with ThreadPoolExecutor(max_workers=self.jobs) as pool:
            self._delete_dir(pool, self.root, root_info)


# ---------------------------------------------------------------- entry point


def validate_target(endpoint, path):
    endpoint = endpoint.rstrip("/")
    if not re.match(r"^root://[^/]+$", endpoint):
        raise Refused(
            f"{endpoint}: expected an EOS endpoint URL root://<host>[:<port>]"
        )
    if path.startswith("/"):
        path = "/" + path.lstrip("/")
    if not path.startswith("/eos/"):
        raise Refused(
            f"{path}: expected an EOS path /eos/... (pass the endpoint via --endpoint)"
        )
    norm = posixpath.normpath(path)
    if not norm.startswith("/eos/"):
        raise Refused(f"{path}: normalized path {norm} escapes /eos/")
    parts = [p for p in norm.split("/") if p]
    if len(parts) < MIN_PATH_DEPTH:
        raise Refused(
            f"{norm}: path has only {len(parts)} components (minimum {MIN_PATH_DEPTH}); "
            "refusing to delete a top-level EOS directory"
        )
    return endpoint, norm


def check_preconditions(eos, path):
    uid, gid = eos.whoami()
    info = eos.fileinfo(path)
    if info is None:
        raise Refused(f"{path} does not exist (or cannot be stated)")
    if not info.is_dir:
        if eos.is_symlink(path):
            raise Refused(
                f"{path} is a symlink, not a directory; pass the canonical directory path "
                "or remove the symlink itself with 'eos rm --no-globbing'"
            )
        raise Refused(
            f"{path} is a file, not a directory; remove it with 'eos rm --no-globbing'"
        )
    if is_immutable(info.acl):
        raise Refused(
            f"{path} is locked (immutable, sys.acl has z:i); unlock it first "
            "with eos_lock.py unlock"
        )
    parent_path = posixpath.dirname(path)
    parent = eos.fileinfo(parent_path)
    if parent is None:
        raise Refused(f"cannot stat parent directory {parent_path}")
    if not parent.is_dir:
        if eos.is_symlink(parent_path):
            raise Refused(
                f"parent {parent_path} is a symlink, not a directory; "
                "pass the canonical directory path"
            )
        raise Refused(f"parent {parent_path} is not a directory")
    if is_immutable(parent.acl):
        raise Refused(
            f"parent directory {parent_path} is locked (immutable, sys.acl has z:i); "
            "unlock it first"
        )
    if info.uid != uid:
        if parent.mode & 0o1000:
            raise Refused(
                f"parent directory {parent_path} has the sticky bit set and {path} "
                f"belongs to uid {info.uid} (caller uid {uid})"
            )
        if parent.acl and acl_forbids_rmdir_of_other(parent.acl, uid, gid):
            raise Refused(
                f"parent directory {parent_path} ACL forbids uid {uid} from removing "
                f"directory {path} owned by uid {info.uid}"
            )
    return uid, gid, info, parent


def run_rm(eos, path, dry_run, jobs, max_files, max_dirs, stop=None):
    stop = stop or NoStop()
    uid, gid, info, parent = check_preconditions(eos, path)

    total_dirs = max(info.treecontainers, info.containers) + 1
    total_files = max(info.treefiles, info.files)
    log(f"target: {eos.mgm}/{path}")
    log(
        f"contents (EOS metadata): {total_dirs:,} directories "
        f"({info.containers:,} direct subdirs), {total_files:,} files "
        f"({info.files:,} direct), {format_size(info.treesize)}"
    )
    log(f"owner uid {info.uid}; caller uid {uid} (gid {gid})")
    recycle = info.attrs.get("sys.recycle") or parent.attrs.get("sys.recycle")
    if recycle:
        log(f"recycle policy: {recycle}")
    else:
        log(
            "note: no sys.recycle attribute on target or parent (deletion is permanent)"
        )
    if dry_run:
        log("dry run: nothing deleted")
        return

    start = time.time()
    remover = Remover(eos, path, uid, gid, max_files, max_dirs, jobs, stop)
    try:
        remover.run(info)
    except Interrupted:
        log(
            f"stopped after removing ~{remover.done_files:,} files, "
            f"{remover.done_dirs:,} dirs ({format_size(remover.done_bytes)})"
        )
        raise

    if eos.fileinfo(path) is not None:
        raise RmError(f"{path} still exists after deletion completed")
    total_bytes = max(remover.done_bytes, info.treesize)
    size_note = f", {format_size(total_bytes)}" if total_bytes else ""
    req_note = f" ({eos.request_count:,} server requests)" if eos.request_count else ""
    log(
        f"removed {path}: ~{remover.done_files:,} files, {remover.done_dirs:,} dirs"
        f"{size_note} in {time.time() - start:.1f} s{req_note}"
    )


def positive_int(value):
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError(f"{value}: expected a positive integer")
    return int(value)


def non_negative_float(value):
    try:
        v = float(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"{value}: expected a non-negative number"
        ) from e
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError(f"{value}: expected a non-negative number")
    return v


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--endpoint",
        required=True,
        metavar="URL",
        help="EOS MGM endpoint URL, e.g. root://cmseos.fnal.gov",
    )
    parser.add_argument(
        "--path",
        required=True,
        help="EOS directory path to remove, e.g. /eos/...",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="check preconditions and print metadata without deleting",
    )
    parser.add_argument(
        "--jobs",
        type=positive_int,
        default=DEFAULT_JOBS,
        help="parallel workers (default %(default)s)",
    )
    parser.add_argument(
        "--delay",
        type=non_negative_float,
        default=DEFAULT_DELAY,
        metavar="SECONDS",
        help="minimum pause between server requests in seconds; 0 disables pacing "
        "(default %(default)s)",
    )
    parser.add_argument(
        "--max-files",
        type=positive_int,
        default=DEFAULT_MAX_FILES,
        help="subdivide subtrees with more files than this (default %(default)s)",
    )
    parser.add_argument(
        "--max-dirs",
        type=positive_int,
        default=DEFAULT_MAX_DIRS,
        help="subdivide subtrees with more subdirectories than this (default %(default)s)",
    )
    args = parser.parse_args(argv)

    try:
        endpoint, folder = validate_target(args.endpoint, args.path)
        with StopSignals() as stop:
            eos = EosClient(endpoint, stop=stop, delay=args.delay)
            run_rm(
                eos,
                folder,
                dry_run=args.dry_run,
                jobs=args.jobs,
                max_files=args.max_files,
                max_dirs=args.max_dirs,
                stop=stop,
            )
    except Refused as e:
        log(f"REFUSED: {e}")
        return 2
    except Interrupted as e:
        log(f"INTERRUPTED: {e}")
        return 3
    except RmError as e:
        log(f"ERROR: {e}")
        return 1
    finally:
        try:
            sys.stdout.flush()
        except OSError:
            sys.stdout = open(os.devnull, "w")
    return 0


if __name__ == "__main__":
    sys.exit(main())
