#!/usr/bin/env python3
"""Unit tests for run_tools/eos_rm.py against an in-memory EOS namespace model."""

import os
import posixpath
import signal
import sys
import threading
import unittest
from unittest import mock

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

from FLAF.run_tools import eos_rm
from FLAF.run_tools.eos_rm import (
    EntryInfo,
    EosClient,
    Interrupted,
    Refused,
    RmError,
    acl_forbids_rmdir_of_other,
    is_immutable,
    parse_fileinfo,
    run_rm,
    validate_target,
)

ME, OTHER, GID = 44535, 55679, 5063
TEMPLATE = f"g:5063:rx!d!u,u:{ME}:rwx+d+u,u:{OTHER}:rwx+d+u"
WEAK_LOCK = "g:5063:rx!d!u"
LOCKED_ACL = f"g:5063:rx,u:{ME}:A,z:i"

eos_rm.READ_RETRY_DELAYS = (0, 0)
eos_rm.WRITE_RETRY_DELAYS = (0, 0)


class Node:
    def __init__(
        self, kind, uid=ME, gid=GID, mode=None, acl=TEMPLATE, size=100, target=None
    ):
        self.kind = kind  # "directory", "file", "symlink"
        self.uid = uid
        self.gid = gid
        self.mode = (
            mode if mode is not None else (0o40755 if kind == "directory" else 0o644)
        )
        self.attrs = {"sys.acl": acl} if kind == "directory" and acl is not None else {}
        self.size = size if kind == "file" else 0
        self.target = target


class FakeEos:
    """In-memory EOS 5.3.38 namespace enforcing find limits, ACLs, locks and symlinks."""

    def __init__(
        self, server_file_limit=100_000, server_dir_limit=50_000, stale_counters=False
    ):
        self.mgm = "root://cmseos.fnal.gov"
        self.server_file_limit = server_file_limit
        self.server_dir_limit = server_dir_limit
        self.stale_counters = stale_counters
        self.uid = ME
        self.gid = GID
        self.nodes = {}
        self.ops = []
        self.lock = threading.RLock()
        self.hook = None
        for p in (
            "/eos",
            "/eos/uscms",
            "/eos/uscms/store",
            "/eos/uscms/store/user",
            "/eos/uscms/store/user/lpcflaf",
        ):
            self.add_dir(p, uid=ME, acl=TEMPLATE)

    @property
    def request_count(self):
        return len(self.ops)

    def add_dir(self, path, uid=ME, acl=TEMPLATE, mode=0o40755, attrs=None):
        n = Node("directory", uid=uid, gid=GID, mode=mode, acl=acl)
        if attrs:
            n.attrs.update(attrs)
        self.nodes[path] = n

    def add_file(self, path, uid=ME, size=100):
        self.nodes[path] = Node("file", uid=uid, gid=GID, size=size)

    def add_symlink(self, path, target, uid=ME):
        self.nodes[path] = Node("symlink", uid=uid, gid=GID, target=target)

    def snapshot(self):
        return {
            p: (n.kind, n.uid, n.mode, dict(n.attrs), n.size, n.target)
            for p, n in self.nodes.items()
        }

    def _call_hook(self, op, path):
        if self.hook is not None:
            self.hook(op, path)

    def _descendants(self, path):
        prefix = path + "/"
        return [(p, n) for p, n in self.nodes.items() if p.startswith(prefix)]

    def _direct_children(self, path):
        return [
            (p, n)
            for p, n in self.nodes.items()
            if posixpath.dirname(p) == path and p != path
        ]

    def _can_remove_from(self, parent_path, child_node):
        parent = self.nodes.get(parent_path)
        if parent is None or parent.kind != "directory":
            raise RmError(f"missing parent {parent_path}")
        if is_immutable(parent.attrs.get("sys.acl", "")):
            raise RmError(f"immutable parent {parent_path}")
        if child_node.uid != self.uid:
            if parent.mode & 0o1000:
                raise RmError(f"sticky parent {parent_path}")
            if parent.attrs.get("sys.acl") and acl_forbids_rmdir_of_other(
                parent.attrs["sys.acl"], self.uid, self.gid
            ):
                raise RmError(f"Unable to rmdir by ACL {parent_path}")

    def whoami(self):
        return self.uid, self.gid

    def is_symlink(self, path):
        with self.lock:
            n = self.nodes.get(path)
            return n is not None and n.kind == "symlink"

    def fileinfo(self, path):
        with self.lock:
            self.ops.append(("fileinfo", path))
            self._call_hook("fileinfo", path)
            n = self.nodes.get(path)
            if n is None:
                return None
            if n.kind != "directory":
                return EntryInfo(
                    path=path, is_dir=False, uid=n.uid, gid=n.gid, mode=n.mode
                )
            if self.stale_counters:
                return EntryInfo(
                    path=path,
                    is_dir=True,
                    uid=n.uid,
                    gid=n.gid,
                    mode=n.mode,
                    treesize=0,
                    treecontainers=0,
                    treefiles=0,
                    containers=0,
                    files=0,
                    attrs=dict(n.attrs),
                )
            desc = self._descendants(path)
            direct = self._direct_children(path)
            return EntryInfo(
                path=path,
                is_dir=True,
                uid=n.uid,
                gid=n.gid,
                mode=n.mode,
                treesize=sum(c.size for _, c in desc if c.kind == "file"),
                treecontainers=sum(1 for _, c in desc if c.kind == "directory"),
                treefiles=sum(1 for _, c in desc if c.kind != "directory"),
                containers=sum(1 for _, c in direct if c.kind == "directory"),
                files=sum(1 for _, c in direct if c.kind != "directory"),
                attrs=dict(n.attrs),
            )

    def list_dirs(self, path, by_size=False):
        with self.lock:
            self.ops.append(("list_dirs", path))
            self._call_hook("list_dirs", path)
            if path not in self.nodes:
                return []
            dirs = [p for p, n in self._direct_children(path) if n.kind == "directory"]
            if by_size:
                return sorted(
                    dirs,
                    key=lambda p: (
                        -sum(
                            c.size for _, c in self._descendants(p) if c.kind == "file"
                        ),
                        p,
                    ),
                )
            return sorted(dirs)

    def list_files(self, path):
        with self.lock:
            self.ops.append(("list_files", path))
            self._call_hook("list_files", path)
            if path not in self.nodes:
                return []
            return sorted(
                p for p, n in self._direct_children(path) if n.kind != "directory"
            )

    def rm_file(self, path):
        with self.lock:
            self.ops.append(("rm_file", path))
            self._call_hook("rm_file", path)
            n = self.nodes.get(path)
            if n is None:
                return
            if n.kind == "directory":
                raise RmError(f"{path}: is a directory")
            parent = self.nodes[posixpath.dirname(path)]
            if is_immutable(parent.attrs.get("sys.acl", "")):
                raise RmError(f"rm {path} failed: immutable directory")
            del self.nodes[path]

    def rm_files_batch(self, paths):
        with self.lock:
            self.ops.append(("rm_files_batch", len(paths)))
            self._call_hook("rm_files_batch", paths[0] if paths else "")
            for p in paths:
                self.rm_file(p)

    def rmdir(self, path):
        with self.lock:
            self.ops.append(("rmdir", path))
            self._call_hook("rmdir", path)
            n = self.nodes.get(path)
            if n is None:
                return "ok"
            if n.kind != "directory":
                raise RmError(f"rmdir {path}: not a directory")
            if self._direct_children(path):
                return "not_empty"
            self._can_remove_from(posixpath.dirname(path), n)
            del self.nodes[path]
            return "ok"

    def rm_recursive(self, path):
        with self.lock:
            self.ops.append(("rm_recursive", path))
            self._call_hook("rm_recursive", path)
            n = self.nodes.get(path)
            if n is None:
                return "ok"
            desc = self._descendants(path)
            n_dirs = sum(1 for _, c in desc if c.kind == "directory")
            n_files = sum(1 for _, c in desc if c.kind != "directory")
            if n_dirs >= self.server_dir_limit or n_files >= self.server_file_limit:
                return "e2big"
            # Mimic RmCmd.cc:326-368: delete files deepest-first, then dirs deepest-first;
            # errors abort with RmError after attempting everything unlocked.
            errors = []
            files = sorted(
                (p for p, c in desc if c.kind != "directory"),
                key=lambda p: p.count("/"),
                reverse=True,
            )
            for fp in files:
                parent = self.nodes[posixpath.dirname(fp)]
                if is_immutable(parent.attrs.get("sys.acl", "")):
                    errors.append(f"error: unable to remove file '{fp}'")
                else:
                    del self.nodes[fp]
            dirs = sorted(
                [path] + [p for p, c in desc if c.kind == "directory"],
                key=lambda p: p.count("/"),
                reverse=True,
            )
            for dp in dirs:
                if self._direct_children(dp):
                    errors.append(
                        f"error: unable to remove directory '{dp}' (not empty)"
                    )
                    continue
                try:
                    self._can_remove_from(posixpath.dirname(dp), self.nodes[dp])
                    del self.nodes[dp]
                except RmError as e:
                    errors.append(str(e))
            if errors:
                raise RmError("\n".join(errors))
            return "ok"


class TestParsingAndValidation(unittest.TestCase):
    def test_validate_target_forms(self):
        self.assertEqual(
            validate_target(
                "root://cmseos.fnal.gov",
                "/eos/uscms/store/user/lpcflaf/HH_bbWW/XHHbbWW/",
            ),
            ("root://cmseos.fnal.gov", "/eos/uscms/store/user/lpcflaf/HH_bbWW/XHHbbWW"),
        )
        self.assertEqual(
            validate_target(
                "root://eoshome-k.cern.ch/",
                "//eos/home-k/kandroso/tmp/",
            ),
            ("root://eoshome-k.cern.ch", "/eos/home-k/kandroso/tmp"),
        )
        self.assertEqual(
            validate_target(
                "root://cmseos.fnal.gov:1094",
                "/eos/uscms/store/user/foo",
            ),
            ("root://cmseos.fnal.gov:1094", "/eos/uscms/store/user/foo"),
        )

    def test_validate_target_refusals(self):
        for endpoint, bad_path in (
            (
                "root://cmseos.fnal.gov",
                "root://cmseos.fnal.gov//eos/uscms/store/user/x",
            ),
            (
                "root://cmseos.fnal.gov",
                "davs://cmseos.fnal.gov:9000/eos/uscms/store/user/x",
            ),
            ("root://cmseos.fnal.gov", "relative/eos/a/b/c"),
            ("root://cmseos.fnal.gov", "/store/user/lpcflaf/x"),
            ("root://cmseos.fnal.gov", "/eos"),
            ("root://cmseos.fnal.gov", "/eos/uscms"),
            ("root://cmseos.fnal.gov", "/eos/uscms/store"),
            ("root://eoshome-k.cern.ch", "/eos/home-k/kandroso"),
            (
                "root://cmseos.fnal.gov",
                "/eos/uscms/store/user/../../../../etc/passwd",
            ),
            ("davs://cmseos.fnal.gov", "/eos/uscms/store/user/x"),
            ("cmseos.fnal.gov", "/eos/uscms/store/user/x"),
            ("root://", "/eos/uscms/store/user/x"),
            ("root://cmseos.fnal.gov/extra", "/eos/uscms/store/user/x"),
        ):
            with self.subTest(endpoint=endpoint, bad_path=bad_path):
                with self.assertRaises(Refused):
                    validate_target(endpoint, bad_path)

    def test_parse_fileinfo_real_outputs(self):
        # Recorded verbatim from cmseos.fnal.gov (EOS 5.3.38)
        dir_line = (
            "keylength.file=45 file=/eos/uscms/store/user/lpcflaf/HH_bbWW/XHHbbWW "
            "treesize=1151835227956 treecontainers=159 treefiles=253045 container=2 files=0 "
            "mtime=1797628351.93679267 ctime=1795217913.80793476 btime=1795217913.80793476 "
            "stime=1797628351.93679267 clock=0 mode=40755 uid=55679 gid=5063 fxid=01a3676c "
            "fid=27486060 ino=27486060 pid=23067202 pxid=015ffa42 etag=1a3676c:1797628351.093 "
            "detached=0 xattrn=sys.acl xattrv=g:5063:rx!d!u,u:44535:rwx+d+u "
            "xattrn=sys.forced.space xattrv=default xattrn=user.acl xattrv= \n"
        )
        info = parse_fileinfo(dir_line)
        self.assertTrue(info.is_dir)
        self.assertEqual(info.path, "/eos/uscms/store/user/lpcflaf/HH_bbWW/XHHbbWW")
        self.assertEqual(info.treesize, 1151835227956)
        self.assertEqual(info.treecontainers, 159)
        self.assertEqual(info.treefiles, 253045)
        self.assertEqual(info.containers, 2)
        self.assertEqual(info.files, 0)
        self.assertEqual(info.uid, 55679)
        self.assertEqual(info.gid, 5063)
        self.assertEqual(info.mode, 0o40755)
        self.assertEqual(info.acl, "g:5063:rx!d!u,u:44535:rwx+d+u")
        self.assertEqual(info.attrs["user.acl"], "")

        # Directory path containing spaces and literal "xattrn="
        spaced = "/eos/uscms/store/user/lpcflaf/sub dir xattrn=foo"
        spaced_line = (
            f"keylength.file={len(spaced.encode('utf-8'))} file={spaced} "
            "treesize=0 treecontainers=0 treefiles=1 container=0 files=1 "
            "mode=40755 uid=44535 gid=5063 xattrn=sys.acl xattrv=g:5063:rx,z:i \n"
        )
        sinfo = parse_fileinfo(spaced_line)
        self.assertEqual(sinfo.path, spaced)
        self.assertTrue(is_immutable(sinfo.acl))

        # File (with sys.vtrace containing spaces) and symlink
        file_line = (
            "keylength.file=42 file=/eos/uscms/store/user/lpcflaf/debug/k.test "
            "size=12 status=healthy mode=0644 uid=44535 gid=5063 "
            "xattrn=sys.vtrace xattrv=[Fri Jan 30 10:25:43 2026] uid:44535 fsid=294 \n"
        )
        finfo = parse_fileinfo(file_line)
        self.assertFalse(finfo.is_dir)
        self.assertEqual(finfo.path, "/eos/uscms/store/user/lpcflaf/debug/k.test")

        symlink_line = (
            "keylength.file=30 file=/eos/uscms/store/group/lpcflaf size=29 "
            "status=locations::uncommitted mode=0000 uid=0 gid=0 layout=plain nrep=0 \n"
        )
        linfo = parse_fileinfo(symlink_line)
        self.assertFalse(linfo.is_dir)

        with self.assertRaises(RmError):
            parse_fileinfo("unexpected output\n")

    def test_acl_helpers(self):
        self.assertTrue(is_immutable("g:5063:rx,u:44535:A,z:i"))
        self.assertFalse(is_immutable("g:5063:rx,u:44535:A,z:i,u:44535:!i"))
        self.assertFalse(is_immutable(TEMPLATE))

        self.assertTrue(acl_forbids_rmdir_of_other(WEAK_LOCK, ME, GID))
        self.assertFalse(acl_forbids_rmdir_of_other(TEMPLATE, ME, GID))
        # egroup +d cannot be resolved client-side -> must not falsely refuse
        self.assertFalse(
            acl_forbids_rmdir_of_other("g:5063:rx!d!u,egroup:cms-flaf:rwx+d+u", ME, GID)
        )


class TestPreconditions(unittest.TestCase):
    def setUp(self):
        self.eos = FakeEos()
        self.target = "/eos/uscms/store/user/lpcflaf/target"

    def test_dry_run_changes_nothing(self):
        self.eos.add_dir(self.target, uid=OTHER)
        self.eos.add_dir(f"{self.target}/sub", uid=OTHER)
        self.eos.add_file(f"{self.target}/sub/a.root", uid=OTHER, size=1000)
        before = self.eos.snapshot()
        run_rm(self.eos, self.target, dry_run=True, jobs=2, max_files=10, max_dirs=5)
        self.assertEqual(self.eos.snapshot(), before)

    def test_refuses_missing_file_symlink_locked_and_acl(self):
        # Missing
        with self.assertRaises(Refused):
            run_rm(
                self.eos, self.target, dry_run=False, jobs=2, max_files=10, max_dirs=5
            )

        # Regular file
        self.eos.add_file(self.target)
        with self.assertRaises(Refused) as ctx:
            run_rm(
                self.eos, self.target, dry_run=False, jobs=2, max_files=10, max_dirs=5
            )
        self.assertIn("file", str(ctx.exception))
        del self.eos.nodes[self.target]

        # Symlink to a real directory
        real = "/eos/uscms/store/user/lpcflaf/real_data"
        self.eos.add_dir(real)
        self.eos.add_file(f"{real}/keep.root")
        self.eos.add_symlink(self.target, real)
        before = self.eos.snapshot()
        with self.assertRaises(Refused) as ctx:
            run_rm(
                self.eos, self.target, dry_run=False, jobs=2, max_files=10, max_dirs=5
            )
        self.assertIn("symlink", str(ctx.exception))
        self.assertEqual(self.eos.snapshot(), before)
        del self.eos.nodes[self.target]

        # Locked target
        self.eos.add_dir(self.target, acl=LOCKED_ACL)
        self.eos.add_file(f"{self.target}/keep.root")
        before = self.eos.snapshot()
        with self.assertRaises(Refused) as ctx:
            run_rm(
                self.eos, self.target, dry_run=False, jobs=2, max_files=10, max_dirs=5
            )
        self.assertIn("locked", str(ctx.exception))
        self.assertEqual(self.eos.snapshot(), before)

        # Locked parent
        parent = "/eos/uscms/store/user/lpcflaf/locked_parent"
        child = f"{parent}/child"
        self.eos.add_dir(parent, acl=LOCKED_ACL)
        self.eos.add_dir(child, acl=TEMPLATE)
        before = self.eos.snapshot()
        with self.assertRaises(Refused) as ctx:
            run_rm(self.eos, child, dry_run=False, jobs=2, max_files=10, max_dirs=5)
        self.assertIn("parent", str(ctx.exception))
        self.assertEqual(self.eos.snapshot(), before)

        # Parent !d without +d and target owned by OTHER -> refused before deleting contents
        weak_parent = "/eos/uscms/store/user/lpcflaf/weak_parent"
        other_child = f"{weak_parent}/other_child"
        self.eos.add_dir(weak_parent, uid=ME, acl=WEAK_LOCK)
        self.eos.add_dir(other_child, uid=OTHER, acl=TEMPLATE)
        self.eos.add_file(f"{other_child}/f.root", uid=OTHER)
        before = self.eos.snapshot()
        with self.assertRaises(Refused):
            run_rm(
                self.eos, other_child, dry_run=False, jobs=2, max_files=10, max_dirs=5
            )
        self.assertEqual(self.eos.snapshot(), before)

        # Parent !d without +d and target owned by ME -> allowed (Remdir.cc:178)
        my_child = f"{weak_parent}/my_child"
        self.eos.add_dir(my_child, uid=ME, acl=TEMPLATE)
        self.eos.add_file(f"{my_child}/f.root", uid=ME)
        run_rm(self.eos, my_child, dry_run=False, jobs=2, max_files=10, max_dirs=5)
        self.assertNotIn(my_child, self.eos.nodes)

        # Sticky parent and target owned by OTHER -> refused
        sticky_parent = "/eos/uscms/store/user/lpcflaf/sticky_parent"
        sticky_child = f"{sticky_parent}/other_child"
        self.eos.add_dir(sticky_parent, uid=ME, mode=0o41755, acl=TEMPLATE)
        self.eos.add_dir(sticky_child, uid=OTHER, acl=TEMPLATE)
        self.eos.add_file(f"{sticky_child}/f.root", uid=OTHER)
        before = self.eos.snapshot()
        with self.assertRaises(Refused):
            run_rm(
                self.eos, sticky_child, dry_run=False, jobs=2, max_files=10, max_dirs=5
            )
        self.assertEqual(self.eos.snapshot(), before)

        # Parent is a symlink -> clear refusal mentioning symlink
        sym_parent = "/eos/uscms/store/user/lpcflaf/sym_parent"
        under_sym = f"{sym_parent}/child"
        self.eos.add_symlink(sym_parent, real)
        self.eos.add_dir(under_sym)
        with self.assertRaises(Refused) as ctx:
            run_rm(self.eos, under_sym, dry_run=False, jobs=2, max_files=10, max_dirs=5)
        self.assertIn("symlink", str(ctx.exception))


class TestRemovalShapes(unittest.TestCase):
    def _populate_xhhbbww_like(
        self, eos, root, n_produced=5, n_staging=12, files_per_leaf=15
    ):
        eos.add_dir(root, uid=OTHER)
        for branch, count in (("produced", n_produced), ("staging", n_staging)):
            eos.add_dir(f"{root}/{branch}", uid=OTHER)
            eos.add_dir(f"{root}/{branch}/nanoAOD_v15", uid=OTHER)
            eos.add_dir(f"{root}/{branch}/nanoAOD_v15/Run3_2024", uid=OTHER)
            for i in range(count):
                leaf = f"{root}/{branch}/nanoAOD_v15/Run3_2024/ds_{i:03d}"
                eos.add_dir(leaf, uid=OTHER)
                for j in range(files_per_leaf):
                    eos.add_file(f"{leaf}/nano_{j}.root", uid=OTHER, size=1000)

    def test_large_nested_tree_xhhbbww_shape(self):
        # Total = (5 + 12) * 15 = 255 files > server limit 60; each leaf = 15 <= max_files 30
        eos = FakeEos(server_file_limit=60, server_dir_limit=30)
        keep = "/eos/uscms/store/user/lpcflaf/HH_bbWW/v2610"
        target = "/eos/uscms/store/user/lpcflaf/HH_bbWW/XHHbbWW"
        eos.add_dir("/eos/uscms/store/user/lpcflaf/HH_bbWW", uid=ME)
        eos.add_dir(keep, uid=ME)
        eos.add_file(f"{keep}/important.root", uid=ME)
        self._populate_xhhbbww_like(eos, target)

        run_rm(eos, target, dry_run=False, jobs=4, max_files=30, max_dirs=15)

        self.assertFalse(
            any(p == target or p.startswith(target + "/") for p in eos.nodes)
        )
        self.assertIn(f"{keep}/important.root", eos.nodes)

    def test_flat_directory_exceeding_server_limit(self):
        # Single flat directory with 120 files (> server_file_limit 25, > max_files 20):
        # after 6 batches of 17 (102 files), 18 remain (<= max_files 20 and > 17), so the
        # tail collapses into one `eos rm -r` instead of 2 more batches + rmdir.
        eos = FakeEos(server_file_limit=25, server_dir_limit=50)
        target = "/eos/uscms/store/user/lpcflaf/flat_huge"
        eos.add_dir(target)
        for i in range(120):
            eos.add_file(f"{target}/file_{i:04d}.root")

        with mock.patch.object(eos_rm, "FILE_BATCH_SIZE", 17):
            run_rm(eos, target, dry_run=False, jobs=1, max_files=20, max_dirs=10)

        self.assertNotIn(target, eos.nodes)
        batch_ops = [op for op in eos.ops if op[0] == "rm_files_batch"]
        self.assertEqual(len(batch_ops), 6)
        self.assertIn(("rm_recursive", target), eos.ops)
        self.assertNotIn(("rmdir", target), eos.ops)

        # If the server limit is below max_files (15 < 20), tail collapse returns e2big
        # and cleanly falls back to finishing the remaining 2 batches + rmdir.
        eos2 = FakeEos(server_file_limit=15, server_dir_limit=50)
        eos2.add_dir(target)
        for i in range(120):
            eos2.add_file(f"{target}/file_{i:04d}.root")

        with mock.patch.object(eos_rm, "FILE_BATCH_SIZE", 17):
            run_rm(eos2, target, dry_run=False, jobs=1, max_files=20, max_dirs=10)

        self.assertNotIn(target, eos2.nodes)
        batch_ops2 = [op for op in eos2.ops if op[0] == "rm_files_batch"]
        self.assertEqual(len(batch_ops2), 8)
        self.assertIn(("rmdir", target), eos2.ops)

    def test_mixed_huge_directory_subdirs_and_many_direct_files(self):
        eos = FakeEos(server_file_limit=20, server_dir_limit=20)
        target = "/eos/uscms/store/user/lpcflaf/mixed_huge"
        eos.add_dir(target)
        for i in range(4):
            eos.add_dir(f"{target}/sub_{i}")
            for j in range(5):
                eos.add_file(f"{target}/sub_{i}/f_{j}.root")
        for i in range(45):
            eos.add_file(f"{target}/direct_{i}.root")

        run_rm(eos, target, dry_run=False, jobs=4, max_files=15, max_dirs=10)
        self.assertFalse(
            any(p == target or p.startswith(target + "/") for p in eos.nodes)
        )

    def test_wide_directory_fanout_multiple_waves(self):
        # 80 direct subdirectories exceeding dir limit, verified across multiple waves
        eos = FakeEos(server_file_limit=1000, server_dir_limit=25)
        target = "/eos/uscms/store/user/lpcflaf/wide_dirs"
        eos.add_dir(target)
        for i in range(80):
            d = f"{target}/d_{i:03d}"
            eos.add_dir(d)
            if i % 3 != 0:  # mix of empty and non-empty leaves
                eos.add_file(f"{d}/x.root")

        run_rm(eos, target, dry_run=False, jobs=2, max_files=100, max_dirs=20)

        self.assertFalse(
            any(p == target or p.startswith(target + "/") for p in eos.nodes)
        )
        # Remainder collapse should avoid calling fileinfo on the last ~20 dirs
        child_fi = [
            op
            for op in eos.ops
            if op[0] == "fileinfo" and op[1].startswith(target + "/")
        ]
        self.assertLess(len(child_fi), 70)

    def test_largest_first_and_remainder_collapse_minimizes_requests(self):
        # Skewed directory: 4 big leaves (20 files each, 20 KB) + 12 small leaves (3 files
        # each, 3 KB) = 116 files total; max_files=40, server_file_limit=50.
        # Deleting the 4 big leaves first leaves 36 files across 12 small leaves (<= 40),
        # so the 12 small leaves + target collapse into 1 `eos rm -r` without calling
        # fileinfo on any of the 12 small leaves.
        eos = FakeEos(server_file_limit=50, server_dir_limit=50)
        keep = "/eos/uscms/store/user/lpcflaf/keep_sibling"
        target = "/eos/uscms/store/user/lpcflaf/skewed"
        eos.add_dir(keep)
        eos.add_file(f"{keep}/safe.root")
        eos.add_dir(target)
        for i in range(12):
            d = f"{target}/a_small_{i:02d}"
            eos.add_dir(d)
            for j in range(3):
                eos.add_file(f"{d}/f_{j}.root", size=1000)
        for i in range(4):
            d = f"{target}/z_big_{i:02d}"
            eos.add_dir(d)
            for j in range(20):
                eos.add_file(f"{d}/f_{j}.root", size=1000)

        run_rm(eos, target, dry_run=False, jobs=1, max_files=40, max_dirs=30)

        self.assertFalse(
            any(p == target or p.startswith(target + "/") for p in eos.nodes)
        )
        self.assertIn(f"{keep}/safe.root", eos.nodes)
        child_fi = [
            p for op, p in eos.ops if op == "fileinfo" and p.startswith(target + "/")
        ]
        # Only the 4 big leaves were inspected; none of the 12 small leaves needed fileinfo
        self.assertEqual(len(child_fi), 4)
        self.assertTrue(all("/z_big_" in p for p in child_fi))
        self.assertIn(("rm_recursive", target), eos.ops)
        self.assertNotIn(("rmdir", target), eos.ops)

    def test_remainder_collapse_e2big_fallback_and_restricted_parent_skip(self):
        # 1. Server limit below max_files: collapsed rm_recursive returns e2big, must
        #    disable further collapse attempts on this dir and finish remaining subdirs.
        eos = FakeEos(server_file_limit=20, server_dir_limit=50)
        target = "/eos/uscms/store/user/lpcflaf/collapse_e2big"
        eos.add_dir(target)
        for i in range(6):
            d = f"{target}/sub_{i:02d}"
            eos.add_dir(d)
            for j in range(8):
                eos.add_file(f"{d}/f_{j}.root", size=1000)

        run_rm(eos, target, dry_run=False, jobs=1, max_files=35, max_dirs=50)
        self.assertFalse(
            any(p == target or p.startswith(target + "/") for p in eos.nodes)
        )
        # Only one collapsed rm_recursive attempt on target (at 32 remaining files), then
        # remaining subdirs were removed individually without looping.
        target_rm_r = [op for op in eos.ops if op == ("rm_recursive", target)]
        self.assertEqual(len(target_rm_r), 1)

        # 2. Restricted (!d) parent must NEVER skip per-child ownership checks via collapse:
        #    first child owned by ME is removed, second child owned by OTHER must be caught
        #    by fileinfo BEFORE emptying it.
        eos2 = FakeEos(server_file_limit=50, server_dir_limit=50)
        weak = "/eos/uscms/store/user/lpcflaf/weak_no_collapse"
        eos2.add_dir(weak, uid=ME, acl=WEAK_LOCK)
        eos2.add_dir(f"{weak}/big_mine", uid=ME, acl=TEMPLATE)
        for j in range(10):
            eos2.add_file(f"{weak}/big_mine/f_{j}.root", uid=ME, size=2000)
        eos2.add_dir(f"{weak}/small_other", uid=OTHER, acl=TEMPLATE)
        for j in range(3):
            eos2.add_file(f"{weak}/small_other/keep_{j}.root", uid=OTHER, size=100)

        with self.assertRaises(RmError) as ctx:
            run_rm(eos2, weak, dry_run=False, jobs=1, max_files=10, max_dirs=10)
        self.assertIn("ACL forbids", str(ctx.exception))
        # small_other's files must be completely untouched (never collapsed into rm_recursive)
        self.assertNotIn(("rm_recursive", weak), eos2.ops)
        for j in range(3):
            self.assertIn(f"{weak}/small_other/keep_{j}.root", eos2.nodes)

    def test_dynamic_e2big_fallback_when_server_limit_below_max_files(self):
        # max_files=1000 > server_file_limit=10: initial rm_recursive returns e2big,
        # must dynamically subdivide both nested trees and flat leaves without looping.
        eos = FakeEos(server_file_limit=10, server_dir_limit=10)
        target = "/eos/uscms/store/user/lpcflaf/e2big_dynamic"
        eos.add_dir(target)
        eos.add_dir(f"{target}/small_leaf")
        for i in range(5):
            eos.add_file(f"{target}/small_leaf/f_{i}.root")
        eos.add_dir(f"{target}/big_leaf")
        for i in range(25):
            eos.add_file(f"{target}/big_leaf/f_{i}.root")

        run_rm(eos, target, dry_run=False, jobs=2, max_files=1000, max_dirs=1000)

        self.assertFalse(
            any(p == target or p.startswith(target + "/") for p in eos.nodes)
        )
        # Confirm big_leaf hit rm_recursive once (e2big) then used batch delete, no loop
        big_rm_r = [
            op for op in eos.ops if op == ("rm_recursive", f"{target}/big_leaf")
        ]
        self.assertEqual(len(big_rm_r), 1)

    def test_stale_zero_fileinfo_counters_still_delete_everything(self):
        eos = FakeEos(server_file_limit=10, server_dir_limit=10, stale_counters=True)
        target = "/eos/uscms/store/user/lpcflaf/stale_tree"
        self._populate_xhhbbww_like(
            eos, target, n_produced=2, n_staging=3, files_per_leaf=12
        )

        run_rm(eos, target, dry_run=False, jobs=2, max_files=100, max_dirs=100)
        self.assertFalse(
            any(p == target or p.startswith(target + "/") for p in eos.nodes)
        )

    def test_symlinks_inside_tree_never_delete_targets(self):
        eos = FakeEos(server_file_limit=5, server_dir_limit=5)
        external = "/eos/uscms/store/user/lpcflaf/keep_me"
        eos.add_dir(external)
        eos.add_file(f"{external}/precious.root")

        target = "/eos/uscms/store/user/lpcflaf/has_links"
        eos.add_dir(target)
        eos.add_symlink(f"{target}/link_top", external)
        eos.add_dir(f"{target}/sub")
        eos.add_symlink(f"{target}/sub/link_sub", external)
        for i in range(10):
            eos.add_file(f"{target}/f_{i}.root")

        run_rm(eos, target, dry_run=False, jobs=2, max_files=3, max_dirs=3)

        self.assertFalse(
            any(p == target or p.startswith(target + "/") for p in eos.nodes)
        )
        self.assertIn(external, eos.nodes)
        self.assertIn(f"{external}/precious.root", eos.nodes)

    def test_locked_subdirectory_aborts_and_stays_intact(self):
        eos = FakeEos(server_file_limit=20, server_dir_limit=20)
        target = "/eos/uscms/store/user/lpcflaf/has_locked"
        eos.add_dir(target)
        eos.add_dir(f"{target}/open_sub")
        for i in range(10):
            eos.add_file(f"{target}/open_sub/f_{i}.root")
        eos.add_dir(f"{target}/locked_sub", acl=LOCKED_ACL)
        eos.add_file(f"{target}/locked_sub/keep.root")

        # Subdivided (max_files=5): locked_sub caught by fileinfo before deleting wave
        before = eos.snapshot()
        with self.assertRaises(RmError) as ctx:
            run_rm(eos, target, dry_run=False, jobs=2, max_files=5, max_dirs=5)
        self.assertIn("locked", str(ctx.exception))
        self.assertEqual(eos.snapshot(), before)

        # Un-subdivided (max_files=100): eos rm -r fails on locked_sub and raises RmError
        with self.assertRaises(RmError):
            run_rm(eos, target, dry_run=False, jobs=2, max_files=100, max_dirs=100)
        self.assertIn(f"{target}/locked_sub/keep.root", eos.nodes)

    def test_child_owned_by_other_under_weak_acl_parent_fails_before_emptying(self):
        eos = FakeEos(server_file_limit=20, server_dir_limit=20)
        target = "/eos/uscms/store/user/lpcflaf/weak_root"
        eos.add_dir(target, uid=ME, acl=WEAK_LOCK)
        eos.add_dir(f"{target}/other_sub", uid=OTHER, acl=TEMPLATE)
        for i in range(10):
            eos.add_file(f"{target}/other_sub/f_{i}.root", uid=OTHER)

        before = eos.snapshot()
        with self.assertRaises(RmError):
            run_rm(eos, target, dry_run=False, jobs=2, max_files=5, max_dirs=5)
        self.assertEqual(eos.snapshot(), before)

    def test_interrupt_and_resume_converges(self):
        # Interrupt after every single mutating step (1, 2, ..., N) and verify that a
        # rerun converges cleanly while leaving sibling data untouched.
        target = "/eos/uscms/store/user/lpcflaf/resumable"
        sibling = "/eos/uscms/store/user/lpcflaf/untouched"

        def make_tree():
            eos = FakeEos(server_file_limit=15, server_dir_limit=15)
            self._populate_xhhbbww_like(
                eos, target, n_produced=2, n_staging=3, files_per_leaf=10
            )
            eos.add_dir(f"{target}/flat")
            for i in range(25):
                eos.add_file(f"{target}/flat/f_{i}.root", uid=OTHER)
            eos.add_dir(sibling)
            eos.add_file(f"{sibling}/ok.root")
            return eos

        # Count total mutating operations in one uninterrupted run
        baseline = make_tree()
        run_rm(baseline, target, dry_run=False, jobs=1, max_files=12, max_dirs=10)
        mut_ops = {"rm_recursive", "rmdir", "rm_files_batch"}
        total_mut = sum(1 for op, _ in baseline.ops if op in mut_ops)
        self.assertGreater(total_mut, 5)

        for cut in range(1, total_mut):
            eos = make_tree()
            seen = [0]

            class SignalAfterCut:
                def __init__(self):
                    self.requested = False

                def check(self):
                    if self.requested:
                        raise Interrupted("stopped on SIGINT")

            stop = SignalAfterCut()

            def hook(op, _path):
                if op in mut_ops:
                    seen[0] += 1
                    if seen[0] >= cut:
                        stop.requested = True

            eos.hook = hook
            with self.assertRaises(Interrupted):
                run_rm(
                    eos,
                    target,
                    dry_run=False,
                    jobs=1,
                    max_files=12,
                    max_dirs=10,
                    stop=stop,
                )
            # Target partially deleted (still exists), resume without hook finishes cleanly
            self.assertIn(target, eos.nodes)
            eos.hook = None
            run_rm(eos, target, dry_run=False, jobs=2, max_files=12, max_dirs=10)
            self.assertFalse(
                any(p == target or p.startswith(target + "/") for p in eos.nodes)
            )
            self.assertIn(f"{sibling}/ok.root", eos.nodes)

    def test_signal_stops_queued_work_inside_active_wave(self):
        # 1. Sequential default (jobs=1): signal during first rm_recursive / fileinfo stops
        #    immediately with 9 remaining siblings untouched.
        eos = FakeEos(server_file_limit=100, server_dir_limit=100)
        target = "/eos/uscms/store/user/lpcflaf/wave_stop"
        eos.add_dir(target)
        for i in range(10):
            d = f"{target}/sub_{i:02d}"
            eos.add_dir(d)
            eos.add_file(f"{d}/a.root")
            eos.add_file(f"{d}/b.root")

        class StopFlag:
            def __init__(self):
                self.requested = False

            def check(self):
                if self.requested:
                    raise Interrupted("stopped on SIGINT")

        stop = StopFlag()
        rm_calls = []

        def on_rm(op, path):
            if op == "rm_recursive":
                rm_calls.append(path)
                stop.requested = True

        eos.hook = on_rm
        with self.assertRaises(Interrupted):
            run_rm(
                eos, target, dry_run=False, jobs=1, max_files=5, max_dirs=5, stop=stop
            )
        self.assertEqual(len(rm_calls), 1)
        remaining_subs = [
            p
            for p in eos.nodes
            if p.startswith(f"{target}/sub_") and p.count("/") == target.count("/") + 1
        ]
        self.assertEqual(len(remaining_subs), 9)

        # 2. Multi-item active wave in _run_pool: queued futures must be cancelled once
        #    stop.requested flips during the first item.
        stop2 = StopFlag()
        ran = []

        def work(x):
            ran.append(x)
            stop2.requested = True
            return x

        remover = eos_rm.Remover(eos, target, ME, GID, 5, 5, 1, stop2)
        with eos_rm.ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaises(Interrupted):
                remover._run_pool(pool, work, list(range(10)))
        self.assertEqual(ran, [0])


class TestEosClient(unittest.TestCase):
    """EosClient against verbatim outputs recorded from cmseos.fnal.gov (EOS 5.3.38)."""

    def make_client(self, *answers):
        client = EosClient("root://cmseos.fnal.gov", delay=0.0)
        calls = []

        def fake_run(cmd):
            calls.append(cmd)
            return answers[len(calls) - 1]

        client._run = fake_run
        client.calls = calls
        return client

    def test_whoami_and_fileinfo_retries(self):
        timeout = (52, "", "[ERROR] Operation expired\n")
        ok_who = (
            0,
            "Virtual Identity: uid=44535 (44535,65534) gid=5063 (99,5063) [authz:gsi]\n",
            "",
        )
        c = self.make_client(timeout, ok_who)
        self.assertEqual(c.whoami(), (44535, 5063))
        self.assertEqual(len(c.calls), 2)

        # Missing path returns None without retrying
        missing = (
            2,
            "",
            "error: cannot stat '/eos/uscms/store/user/lpcflaf/missing'\n (errc=2) (No such file or directory)\n",
        )
        c2 = self.make_client(missing)
        self.assertIsNone(c2.fileinfo("/eos/uscms/store/user/lpcflaf/missing"))
        self.assertEqual(len(c2.calls), 1)

        # Auth failure fails fast without retrying
        auth = (51, "", "[FATAL] Auth failed: No protocols left to try\n")
        c3 = self.make_client(auth)
        with self.assertRaises(RmError):
            c3.fileinfo("/eos/uscms/store/user/lpcflaf/x")
        self.assertEqual(len(c3.calls), 1)

    def test_list_dirs_and_files_including_question_mark_fallback(self):
        c = self.make_client(
            (0, "/eos/a/b/c/d/sub1\n/eos/a/b/c/d/sub 2\n", ""),
            (0, "/eos/a/b/c/d/.hidden\n/eos/a/b/c/d/link\n", ""),
            (
                54,
                "",
                "[ERROR] Server responded with an error: [3011] No such file or directory\n",
            ),
        )
        self.assertEqual(
            c.list_dirs("/eos/a/b/c/d"), ["/eos/a/b/c/d/sub1", "/eos/a/b/c/d/sub 2"]
        )
        self.assertEqual(
            c.list_files("/eos/a/b/c/d"), ["/eos/a/b/c/d/.hidden", "/eos/a/b/c/d/link"]
        )
        self.assertEqual(c.list_dirs("/eos/a/b/c/gone"), [])
        self.assertEqual(
            c.calls[0],
            ["xrdfs", "cmseos.fnal.gov", "ls", "/eos/a/b/c/d?ls.skip.files=1"],
        )
        self.assertEqual(
            c.calls[1],
            ["xrdfs", "cmseos.fnal.gov", "ls", "/eos/a/b/c/d?ls.skip.directories=1"],
        )

        # Unexpected stdout entry outside parent or dot-entry must raise RmError
        with self.assertRaises(RmError):
            self.make_client((0, "/eos/other/place\n", "")).list_dirs("/eos/a/b/c/d")
        with self.assertRaises(RmError):
            self.make_client((0, "/eos/a/b/c/d/..\n", "")).list_dirs("/eos/a/b/c/d")

        # Path containing '?' must fall back to eos ls -aF --no-globbing
        qpath = "/eos/a/b/c/dir?1"
        c_q = self.make_client(
            (0, "./\n../\nsub/\nfile.root\nlink_to_dir\n", ""),
            (0, "./\n../\nsub/\nfile.root\nlink_to_dir\n", ""),
        )
        self.assertEqual(c_q.list_dirs(qpath), [f"{qpath}/sub"])
        self.assertEqual(
            c_q.list_files(qpath), [f"{qpath}/file.root", f"{qpath}/link_to_dir"]
        )
        self.assertEqual(
            c_q.calls[0],
            ["eos", "root://cmseos.fnal.gov", "ls", "-aF", "--no-globbing", qpath],
        )

    def test_list_dirs_by_size_real_outputs_and_validation(self):
        # Verbatim xrdfs ls -l format recorded from cmseos.fnal.gov (EOS 5.3.38) and
        # eoshome-k.cern.ch (EOS 5.4.11), including 0-byte dirs and spaces in paths.
        ls_long_out = (
            "drwxr-xr-x muahmad us_cms  5382902528 2026-11-24 04:47:07 /eos/a/b/c/d/mid\n"
            "drwxr-xr-x muahmad us_cms           0 2026-11-22 23:53:46 /eos/a/b/c/d/empty\n"
            "drwxr-xr-x muahmad us_cms 17328966000 2026-12-15 02:00:14 /eos/a/b/c/d/big dir\n"
        )
        c = self.make_client(
            (0, ls_long_out, ""),
            (
                54,
                "",
                "[ERROR] Server responded with an error: [3011] No such file or directory\n",
            ),
        )
        self.assertEqual(
            c.list_dirs("/eos/a/b/c/d", by_size=True),
            ["/eos/a/b/c/d/big dir", "/eos/a/b/c/d/mid", "/eos/a/b/c/d/empty"],
        )
        self.assertEqual(
            c.calls[0],
            ["xrdfs", "cmseos.fnal.gov", "ls", "-l", "/eos/a/b/c/d?ls.skip.files=1"],
        )
        self.assertEqual(c.list_dirs("/eos/a/b/c/gone", by_size=True), [])

        # Classic non-extended XRootD 5.x format and '?' null-stat format (concurrently
        # vanished entry) must both parse cleanly and sort largest-first.
        classic_out = (
            "drwx 2026-11-24 04:47:07  5000 /eos/a/b/c/d/mid\n"
            "---- 0000-00-00 00:00:00            ? /eos/a/b/c/d/vanished\n"
            "drwx 2026-12-15 02:00:14 90000 /eos/a/b/c/d/big dir\n"
        )
        self.assertEqual(
            self.make_client((0, classic_out, "")).list_dirs(
                "/eos/a/b/c/d", by_size=True
            ),
            ["/eos/a/b/c/d/big dir", "/eos/a/b/c/d/mid", "/eos/a/b/c/d/vanished"],
        )

        # Malformed or out-of-parent lines must raise RmError
        for bad_line in (
            "not a valid ls -l line\n",
            "[!] Some of the requests failed\n",
            "drwxr-xr-x u g 10 2026-12-15 02:00:14 /eos/other/place\n",
            "drwxr-xr-x u g 10 2026-12-15 02:00:14 /eos/a/b/c/d/..\n",
        ):
            with self.subTest(bad_line=bad_line):
                with self.assertRaises(RmError):
                    self.make_client((0, bad_line, "")).list_dirs(
                        "/eos/a/b/c/d", by_size=True
                    )

    def test_pacing_adaptive_cooldown_and_request_count(self):
        fake_proc = mock.Mock(returncode=0, stdout="", stderr="")
        slept = []
        # Simulated monotonic clock:
        # Req 1 (fast fileinfo): wait@100.0 -> start@100.0 -> end@100.1 -> record@100.1
        # Req 2 (slow fileinfo, 10s >= SLOW_OP_SECONDS):
        #   wait@100.15 (waits 0.15s) -> start@100.3 -> end@110.3 -> record@110.3 (+2.5s cooldown)
        # Req 3 (after slow req): wait@110.3 (waits 2.5s) -> start@112.8 -> end@112.9 -> record@112.9
        times = iter(
            [
                100.0,
                100.0,
                100.1,
                100.1,
                100.15,
                100.3,
                110.3,
                110.3,
                110.3,
                112.8,
                112.9,
                112.9,
            ]
        )
        client = EosClient("root://cmseos.fnal.gov", delay=0.2)
        client._sleep_retry = lambda d: slept.append(round(d, 3))
        with mock.patch("subprocess.run", return_value=fake_proc):
            with mock.patch.object(
                eos_rm.time, "monotonic", side_effect=lambda: next(times)
            ):
                client._run(
                    ["eos", "root://cmseos.fnal.gov", "fileinfo", "/eos/a/b/c/d", "-m"]
                )
                client._run(
                    ["eos", "root://cmseos.fnal.gov", "fileinfo", "/eos/a/b/c/d", "-m"]
                )
                client._run(
                    ["eos", "root://cmseos.fnal.gov", "fileinfo", "/eos/a/b/c/d", "-m"]
                )

        self.assertEqual(client.request_count, 3)
        self.assertEqual(slept, [0.15, 2.5])

        # delay=0 disables both fixed pacing and adaptive cooldown
        slept_zero = []
        client0 = EosClient("root://cmseos.fnal.gov", delay=0.0)
        client0._sleep_retry = lambda d: slept_zero.append(d)
        with mock.patch("subprocess.run", return_value=fake_proc):
            client0._run(["eos", "root://cmseos.fnal.gov", "whoami"])
            client0._run(["eos", "root://cmseos.fnal.gov", "whoami"])
        self.assertEqual(client0.request_count, 2)
        self.assertEqual(slept_zero, [])

    def test_is_symlink_uses_json_fileinfo(self):
        c = self.make_client(
            (0, '{"path": "/eos/a/b/c/l?1", "target": "/eos/a/b/c/real"}\n', ""),
            (0, '{"path": "/eos/a/b/c/f?1", "size": 12}\n', ""),
            (2, "", "error: cannot stat '/eos/a/b/c/missing'\n"),
        )
        self.assertTrue(c.is_symlink("/eos/a/b/c/l?1"))
        self.assertFalse(c.is_symlink("/eos/a/b/c/f?1"))
        self.assertFalse(c.is_symlink("/eos/a/b/c/missing"))
        self.assertEqual(
            c.calls[0],
            ["eos", "-j", "root://cmseos.fnal.gov", "fileinfo", "/eos/a/b/c/l?1"],
        )

    def test_rm_recursive_responses(self):
        # E2BIG from RmCmd.cc:203
        e2big = (
            7,
            "",
            "error: the directory tree exceeds the configured query limit for you - ask an administrator to increase your query limit or split the operation into several deletions\n",
        )
        self.assertEqual(self.make_client(e2big).rm_recursive("/eos/a/b/c/d"), "e2big")

        # Legacy Rm.cc truncated find warning (rc=0) must also trigger subdivision
        legacy_trunc = (
            0,
            "",
            "warning: find results are limited for you to nfiles=100000 - result is truncated!\n",
        )
        self.assertEqual(
            self.make_client(legacy_trunc).rm_recursive("/eos/a/b/c/d"), "e2big"
        )

        # Already removed (ENOENT) -> ok
        enoent = (2, "", "error: no such file or directory with path '/eos/a/b/c/d'\n")
        self.assertEqual(self.make_client(enoent).rm_recursive("/eos/a/b/c/d"), "ok")

        # Recycle-bin ENOENT (rc=2, RmCmd.cc:309-314) must NOT be misclassified as ok!
        recycle_enoent = (
            2,
            "",
            "error: failed to recycle path '/eos/a/b/c/d/'\n"
            "reason: No such file or directory\n",
        )
        with self.assertRaises(RmError):
            self.make_client(
                recycle_enoent, recycle_enoent, recycle_enoent
            ).rm_recursive("/eos/a/b/c/d")

        # Recycle-bin success -> ok
        recycled = (
            0,
            "success: you can recycle this deletion using 'recycle restore pxid:0000000001a3676c'\n",
            "",
        )
        self.assertEqual(self.make_client(recycled).rm_recursive("/eos/a/b/c/d"), "ok")

        # Locked subdir (rc=39, recorded from live probe!) -> permanent error, no retry
        locked_err = (
            39,
            "",
            "error: unable to remove file '/eos/a/b/c/d/locked/stay.txt'\n"
            "error: unable to remove directory '/eos/a/b/c/d/locked/'\n"
            "reason: Unable to rmdir - Directory not empty\n",
        )
        c_lock = self.make_client(locked_err)
        with self.assertRaises(RmError):
            c_lock.rm_recursive("/eos/a/b/c/d")
        self.assertEqual(len(c_lock.calls), 1)

        # Transient timeout -> retried and succeeds
        c_retry = self.make_client(
            (110, "", "[ERROR] Operation expired\n"), (0, "", "")
        )
        self.assertEqual(c_retry.rm_recursive("/eos/a/b/c/d"), "ok")
        self.assertEqual(len(c_retry.calls), 2)

    def test_rmdir_and_rm_file_question_mark_routing(self):
        c = self.make_client(
            (
                54,
                "",
                "[ERROR] Server responded with an error: [3011] No such file or directory\n",
            ),
            (
                54,
                "",
                "[ERROR] Server responded with an error: [3005] Unable to rmdir - Directory not empty\n",
            ),
            (0, "", ""),
            (0, "", ""),
        )
        self.assertEqual(c.rmdir("/eos/a/b/c/d"), "ok")
        self.assertEqual(c.rmdir("/eos/a/b/c/d2"), "not_empty")
        self.assertEqual(c.rmdir("/eos/a/b/c/d?q"), "ok")
        c.rm_file("/eos/a/b/c/a?b.txt")
        self.assertEqual(
            c.calls[2], ["eos", "root://cmseos.fnal.gov", "rmdir", "/eos/a/b/c/d?q"]
        )
        self.assertEqual(
            c.calls[3],
            [
                "eos",
                "root://cmseos.fnal.gov",
                "rm",
                "--no-globbing",
                "/eos/a/b/c/a?b.txt",
            ],
        )

    def test_rm_files_batch_multi_arg_progress_fatal_and_byte_cap(self):
        # Multi-arg xrdfs rm stops at first error (even ENOENT); progress must reset
        # retries and immediately continue the remaining paths without sleeping.
        out_1 = (
            "rm /eos/a/b/c/f1.root : [SUCCESS] \n"
            "rm /eos/a/b/c/a b.txt : [SUCCESS] \n"
            "rm /eos/a/b/c/gone1.root : [ERROR] Error response: no such file or directory\n"
        )
        out_2 = "rm /eos/a/b/c/gone2.root : [ERROR] Error response: no such file or directory\n"
        out_3 = "rm /eos/a/b/c/gone3.root : [ERROR] Error response: no such file or directory\n"
        out_4 = "rm /eos/a/b/c/retry_me.root : [FATAL] Connection error\n"
        out_5 = "rm /eos/a/b/c/retry_me.root : [SUCCESS] \n"
        c = self.make_client(
            (0, "", ""),  # '?' path routed to eos rm --no-globbing
            (54, out_1, ""),  # stops at gone1 (progress -> reset stalled)
            (54, out_2, ""),  # stops at gone2 (progress -> reset stalled)
            (54, out_3, ""),  # stops at gone3 (progress -> reset stalled)
            (51, out_4, ""),  # transient [FATAL] (no progress -> retry 1)
            (0, out_5, ""),  # succeeds
        )
        c.rm_files_batch(
            [
                "/eos/a/b/c/f1.root",
                "/eos/a/b/c/a b.txt",
                "/eos/a/b/c/gone1.root",
                "/eos/a/b/c/gone2.root",
                "/eos/a/b/c/gone3.root",
                "/eos/a/b/c/retry_me.root",
                "/eos/a/b/c/a?b.txt",
            ]
        )
        self.assertEqual(
            c.calls[0],
            [
                "eos",
                "root://cmseos.fnal.gov",
                "rm",
                "--no-globbing",
                "/eos/a/b/c/a?b.txt",
            ],
        )
        self.assertEqual(
            c.calls[1],
            [
                "xrdfs",
                "cmseos.fnal.gov",
                "rm",
                "/eos/a/b/c/f1.root",
                "/eos/a/b/c/a b.txt",
                "/eos/a/b/c/gone1.root",
                "/eos/a/b/c/gone2.root",
                "/eos/a/b/c/gone3.root",
                "/eos/a/b/c/retry_me.root",
            ],
        )
        self.assertEqual(
            c.calls[5], ["xrdfs", "cmseos.fnal.gov", "rm", "/eos/a/b/c/retry_me.root"]
        )

        # Mid-batch [FATAL] Auth failed after a [SUCCESS] must fail fast in 1 call
        fatal_auth = (
            "rm /eos/a/b/c/ok.root : [SUCCESS] \n"
            "rm /eos/a/b/c/blocked.root : [FATAL] Auth failed: No protocols left to try\n"
        )
        c_auth = self.make_client((51, fatal_auth, ""))
        with self.assertRaises(RmError) as ctx:
            c_auth.rm_files_batch(["/eos/a/b/c/ok.root", "/eos/a/b/c/blocked.root"])
        self.assertIn("FATAL", str(ctx.exception))
        self.assertEqual(len(c_auth.calls), 1)

        # Permanent [ERROR] permission denied fails fast in 1 call
        perm_out = (
            "rm /eos/a/b/c/locked.root : [ERROR] Error response: permission denied\n"
        )
        c_perm = self.make_client((54, perm_out, ""))
        with self.assertRaises(RmError):
            c_perm.rm_files_batch(["/eos/a/b/c/locked.root"])
        self.assertEqual(len(c_perm.calls), 1)

        # Byte-length chunking splits batches before hitting argv limits
        paths = [f"/eos/a/b/c/{'x' * 40}_{i}" for i in range(5)]
        chunks = list(
            eos_rm._chunk_by_count_and_bytes(paths, max_count=500, max_bytes=120)
        )
        self.assertEqual(len(chunks), 3)
        self.assertEqual([p for ch in chunks for p in ch], paths)

    def test_missing_client_binary_raises_rm_error(self):
        client = EosClient("root://cmseos.fnal.gov", delay=0.0)
        with mock.patch("subprocess.run", side_effect=FileNotFoundError("xrdfs")):
            with self.assertRaises(RmError) as ctx:
                client._run(["xrdfs", "cmseos.fnal.gov", "ls", "/eos/a/b/c/d"])
        self.assertIn("not found in PATH", str(ctx.exception))

    def test_cli_exit_codes_and_arg_validation(self):
        ep = "root://cmseos.fnal.gov"
        # --endpoint and --path are required; positional path, --apply and bad numbers rejected
        for bad_argv in (
            ["--path", "/eos/a/b/c/d"],
            ["--endpoint", ep],
            ["/eos/a/b/c/d"],
            ["--endpoint", ep, "/eos/a/b/c/d"],
            ["--endpoint", ep, "--path", "/eos/a/b/c/d", "--apply"],
            ["--endpoint", ep, "--path", "/eos/a/b/c/d", "--jobs", "0"],
            ["--endpoint", ep, "--path", "/eos/a/b/c/d", "--max-files", "0"],
            ["--endpoint", ep, "--path", "/eos/a/b/c/d", "--delay", "-0.1"],
            ["--endpoint", ep, "--path", "/eos/a/b/c/d", "--delay", "nan"],
            ["--endpoint", ep, "--path", "/eos/a/b/c/d", "--delay", "inf"],
            ["--endpoint", ep, "--path", "/eos/a/b/c/d", "--delay", "fast"],
        ):
            with self.subTest(bad_argv=bad_argv):
                with self.assertRaises(SystemExit):
                    eos_rm.main(bad_argv)
        # Refused shallow path -> exit code 2
        self.assertEqual(
            eos_rm.main(["--endpoint", ep, "--path", "/eos/uscms/store"]), 2
        )
        # Default executes deletion with overload-safe defaults; --dry-run sets dry_run=True
        with mock.patch.object(eos_rm, "run_rm", return_value=None) as m_rm:
            self.assertEqual(
                eos_rm.main(["--endpoint", ep, "--path", "/eos/a/b/c/d"]), 0
            )
            self.assertFalse(m_rm.call_args.kwargs["dry_run"])
            self.assertEqual(m_rm.call_args.kwargs["jobs"], 1)
            self.assertEqual(m_rm.call_args.kwargs["max_files"], 50_000)
            self.assertEqual(m_rm.call_args.kwargs["max_dirs"], 10_000)
            self.assertEqual(m_rm.call_args.args[0].delay, eos_rm.DEFAULT_DELAY)
            self.assertEqual(
                eos_rm.main(
                    [
                        "--endpoint",
                        ep,
                        "--path",
                        "/eos/a/b/c/d",
                        "--dry-run",
                        "--delay",
                        "0",
                    ]
                ),
                0,
            )
            self.assertTrue(m_rm.call_args.kwargs["dry_run"])
            self.assertEqual(m_rm.call_args.args[0].delay, 0.0)
        # StopSignals marks interrupted -> exit code 3; RmError -> exit code 1
        with mock.patch.object(eos_rm, "run_rm", side_effect=Interrupted("SIGINT")):
            self.assertEqual(
                eos_rm.main(["--endpoint", ep, "--path", "/eos/a/b/c/d"]), 3
            )
        with mock.patch.object(eos_rm, "run_rm", side_effect=RmError("boom")):
            self.assertEqual(
                eos_rm.main(["--endpoint", ep, "--path", "/eos/a/b/c/d"]), 1
            )

    def test_stop_signals_handler(self):
        with eos_rm.StopSignals() as stop:
            os.kill(os.getpid(), signal.SIGINT)
            self.assertTrue(stop.requested)
            self.assertEqual(stop.received, "SIGINT")
            with self.assertRaises(Interrupted):
                stop.check()


if __name__ == "__main__":
    unittest.main()
