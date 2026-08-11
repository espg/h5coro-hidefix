"""Hermetic tests for the zagg sidecar backend pieces (no zagg installed).

Protocol-shape conformance runs against ``zagg_protocol_stub`` (pinned to
englacial/zagg 5373699a4270431470edf3a490397161f558f82b — see that file);
manifest parsing + reconstruction round-trips run against a synthetic
parquet manifest in zagg's write-back schema.
"""

import inspect
import json
import subprocess
import sys
import types

import numpy as np
import pytest

from h5coro_hidefix import Index
from h5coro_hidefix.manifest import MANIFEST_COLUMNS, datasets_from_manifest

DSETS = ["/gt1l/heights/h_ph", "/gt1l/heights/signal_conf_ph", "/meta/plain"]


def test_base_import_pulls_no_heavy_deps():
    """`import h5coro_hidefix` alone must not import zagg/pandas/pyarrow."""
    code = (
        "import sys; import h5coro_hidefix; "
        "bad = [m for m in ('zagg', 'pandas', 'pyarrow', 'h5coro_hidefix.zagg_backend') "
        "if m in sys.modules]; "
        "assert not bad, bad; print('clean')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "clean"


# ---------------------------------------------------------------------------
# Manifest construction helpers (zagg's write-back schema, gzip as BOOL)
# ---------------------------------------------------------------------------


def _manifest_columns(idx, names):
    """Build manifest columns exactly as zagg's inline write-back emits them:
    dtype in np.dtype().str form, JSON tuple cells, gzip as a boolean."""
    cols = {c: [] for c in MANIFEST_COLUMNS}
    for name in names:
        addrs, sizes, offsets = idx.chunks(name)
        filt = idx.filters(name)
        shape = list(idx.shape(name))
        chunk_shape = list(idx.chunk_shape(name))
        grid = [-(-d // c) for d, c in zip(shape, chunk_shape)]
        step = [1] * len(grid)
        for d in range(len(grid) - 2, -1, -1):
            step[d] = grid[d + 1] * step[d + 1]
        for a, s, off in zip(addrs, sizes, offsets):
            cols["dataset"].append(name)
            cols["chunk_idx"].append(
                sum((int(o) // c) * st for o, c, st in zip(off, chunk_shape, step))
            )
            cols["elem_start"].append(int(off[0]))
            cols["elem_end"].append(min(int(off[0]) + chunk_shape[0], shape[0]))
            cols["byte_offset"].append(int(a))
            cols["nbytes"].append(int(s))
            cols["filter_mask"].append(0)
            cols["chunk_offset"].append(json.dumps([int(o) for o in off]))
            cols["dtype"].append(np.dtype(idx.dtype(name)).str)
            cols["shape"].append(json.dumps(shape))
            cols["chunk_shape"].append(json.dumps(chunk_shape))
            cols["gzip"].append(filt["gzip"] is not None)  # BOOL, per the contract
            cols["shuffle"].append(filt["shuffle"])
    return cols


@pytest.fixture(scope="module")
def idx(h5file):
    return Index(h5file)


def _assert_reads_identical(vidx, idx, h5file, names):
    for name in names:
        n = idx.shape(name)[0]
        spans = [(None, None), (0, 1), (max(0, n - 3), n), (min(3, n), min(3, n))]
        for start, end in spans:
            expect = idx.read(name, start, end)
            got = vidx.read(name, start, end)
            assert got.shape == expect.shape
            assert got.dtype == expect.dtype
            assert got.tobytes() == expect.tobytes()
            addrs, sizes, _ = vidx.read_plan(name, start, end)
            with open(h5file, "rb") as f:
                bufs = []
                for a, s in zip(addrs, sizes):
                    f.seek(int(a))
                    bufs.append(f.read(int(s)))
            got = vidx.read_from_buffers(name, bufs, start, end)
            assert got.tobytes() == expect.tobytes()


def test_manifest_columns_round_trip(idx, h5file):
    cols = _manifest_columns(idx, DSETS)
    specs = datasets_from_manifest(cols)
    assert sorted(specs) == sorted(DSETS)
    vidx = Index.from_chunks(h5file, specs)
    _assert_reads_identical(vidx, idx, h5file, DSETS)


def test_manifest_parquet_round_trip(idx, h5file, tmp_path):
    """The real interchange: columns -> parquet (pyarrow) -> columns -> Index."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    cols = _manifest_columns(idx, DSETS)
    path = tmp_path / "granule.parquet"
    pq.write_table(pa.table(cols), path)
    back = pq.read_table(path).to_pydict()
    assert back["gzip"][0] in (True, False)  # bool column survives parquet
    vidx = Index.from_chunks(h5file, datasets_from_manifest(back))
    _assert_reads_identical(vidx, idx, h5file, DSETS)


def test_manifest_skips_unmappable_dtype(idx):
    cols = _manifest_columns(idx, DSETS)
    cols["dtype"] = ["" for _ in cols["dtype"]]
    assert datasets_from_manifest(cols) == {}


def test_manifest_missing_column(idx):
    cols = _manifest_columns(idx, DSETS[:1])
    del cols["byte_offset"]
    with pytest.raises(KeyError, match="byte_offset"):
        datasets_from_manifest(cols)


def test_manifest_malformed_json(idx):
    cols = _manifest_columns(idx, DSETS[:1])
    cols["chunk_offset"][0] = "not json"
    with pytest.raises(ValueError, match="malformed JSON"):
        datasets_from_manifest(cols)


# ---------------------------------------------------------------------------
# Protocol conformance against the pinned stub (no zagg env needed)
# ---------------------------------------------------------------------------


@pytest.fixture()
def sidecar_cls(monkeypatch):
    """Import h5coro_hidefix.zagg_backend against the pinned protocol stub."""
    import zagg_protocol_stub as stub

    zagg_pkg = types.ModuleType("zagg")
    zagg_index = types.ModuleType("zagg.index")
    zagg_index.VirtualIndex = stub.VirtualIndex
    zagg_pkg.index = zagg_index
    monkeypatch.setitem(sys.modules, "zagg", zagg_pkg)
    monkeypatch.setitem(sys.modules, "zagg.index", zagg_index)
    monkeypatch.delitem(sys.modules, "h5coro_hidefix.zagg_backend", raising=False)
    from h5coro_hidefix.zagg_backend import SidecarIndex

    yield SidecarIndex
    monkeypatch.delitem(sys.modules, "h5coro_hidefix.zagg_backend", raising=False)


class TestProtocolShape:
    def test_subclass_and_registry_attrs(self, sidecar_cls):
        import zagg_protocol_stub as stub

        assert issubclass(sidecar_cls, stub.VirtualIndex)
        assert sidecar_cls.name == "sidecar"
        assert sidecar_cls.config_keys == frozenset({"store", "on_miss"})
        assert sidecar_cls.required_config_keys == frozenset({"store"})
        assert sidecar_cls.required_config_keys <= sidecar_cls.config_keys

    def test_method_signatures_match_protocol(self, sidecar_cls):
        import zagg_protocol_stub as stub

        for meth in ("read_group", "finish_granule"):
            got = inspect.signature(getattr(sidecar_cls, meth))
            want = inspect.signature(getattr(stub.VirtualIndex, meth))
            assert list(got.parameters) == list(want.parameters), meth
            for p in want.parameters.values():
                assert got.parameters[p.name].default == p.default, (meth, p.name)

    def test_validate_config(self, sidecar_cls):
        ds_ok = {"read_plan": {"spatial_index": "segments"}}
        sidecar_cls.validate_index_config({"backend": "sidecar", "store": "/x"}, ds_ok)
        with pytest.raises(ValueError, match="requires 'store'"):
            sidecar_cls.validate_index_config({"backend": "sidecar"}, ds_ok)
        with pytest.raises(ValueError, match="on_miss"):
            sidecar_cls.validate_index_config(
                {"backend": "sidecar", "store": "/x", "on_miss": "explode"}, ds_ok
            )
        # Flat (read-plan-less) sources are accepted -- both read routes are
        # served since the zagg 0.15 full-read seam (mirrors inline).
        sidecar_cls.validate_index_config({"backend": "sidecar", "store": "/x"}, {})
        sidecar_cls.validate_index_config(
            {"backend": "sidecar", "store": "/x"}, {"read_plan": {}}
        )
        with pytest.raises(ValueError, match="mutually exclusive"):
            sidecar_cls.validate_index_config(
                {"backend": "sidecar", "store": "/x"},
                {"read_plan": {"spatial_index": "s", "chunk_boundaries": "p"}},
            )
        # read_workers is gated at backend resolution (submission time), not
        # left to blow up inside a per-group read.
        for bad in (0, -1, True, "eight", 2.5):
            with pytest.raises(ValueError, match="read_workers"):
                sidecar_cls.validate_index_config(
                    {"backend": "sidecar", "store": "/x"}, {"read_workers": bad}
                )
        sidecar_cls.validate_index_config(
            {"backend": "sidecar", "store": "/x"}, {"read_workers": 4}
        )

    def test_from_index_config(self, sidecar_cls):
        b = sidecar_cls.from_index_config({"backend": "sidecar", "store": "/s"})
        assert (b.store, b.on_miss) == ("/s", "fallback")
        b = sidecar_cls.from_index_config(
            {"backend": "sidecar", "store": "/s", "on_miss": "build"}
        )
        assert b.on_miss == "build"

    def test_read_fn_serves_planned_slices(self, sidecar_cls, idx, h5file):
        """The addressing seam end-to-end with a fake credentialed driver:
        read_fn(path, hyperslice) must equal direct Index reads."""

        class _FakeH5:
            resource = str(h5file)

            @staticmethod
            def ioRequest(pos, size, caching=True, prefetch=False):  # noqa: N802
                with open(h5file, "rb") as f:
                    f.seek(pos)
                    return f.read(size)

        backend = sidecar_cls(store="unused")
        cols = _manifest_columns(idx, DSETS)
        vidx = Index.from_chunks(h5file, datasets_from_manifest(cols))
        read_fn = backend._read_fn_for(vidx, _FakeH5)
        n = idx.shape("/gt1l/heights/h_ph")[0]
        for path in DSETS[:2]:
            full = read_fn(path)
            assert full.tobytes() == idx.read(path).tobytes()
            got = read_fn(path, [(5, 800), (2500, 2501)])
            expect = np.concatenate([idx.read(path, 5, 800), idx.read(path, 2500, 2501)])
            assert got.tobytes() == expect.tobytes()
        one = read_fn("/gt1l/heights/h_ph", [(n - 1, n)])
        assert one.shape == (1,)

    def test_pooled_fetches_byte_identical_and_ordered(self, sidecar_cls, idx, h5file):
        """workers=8 must equal workers=1 byte-for-byte even when fetch
        completion order is scrambled -- read_from_buffers depends on the
        buffers arriving in read_plan order (zagg issue #170)."""
        import threading
        import time

        class _JitteredH5:
            resource = str(h5file)
            calls: list = []
            lock = threading.Lock()

            @classmethod
            def ioRequest(cls, pos, size, caching=True, prefetch=False):  # noqa: N802
                # Later offsets return FIRST: completion order is the exact
                # reverse of submission order, so any ordering bug shows.
                with cls.lock:
                    cls.calls.append(pos)
                    rank = len(cls.calls)
                time.sleep(max(0.0, 0.03 - 0.005 * rank))
                with open(h5file, "rb") as f:
                    f.seek(pos)
                    return f.read(size)

        backend = sidecar_cls(store="unused")
        cols = _manifest_columns(idx, DSETS)
        vidx = Index.from_chunks(h5file, datasets_from_manifest(cols))
        serial = backend._read_fn_for(vidx, _JitteredH5, workers=1)
        pooled = backend._read_fn_for(vidx, _JitteredH5, workers=8)
        for path in DSETS[:2]:
            assert pooled(path).tobytes() == serial(path).tobytes()
            # (500, 3500) spans multiple chunks so the hyperslab arm also
            # exercises the pool, not just the single-chunk serial branch.
            hs = [(5, 800), (500, 3500), (2500, 2501)]
            assert pooled(path, hs).tobytes() == serial(path, hs).tobytes()
        assert len(_JitteredH5.calls) > 0

    def test_fetch_budget_caps_concurrent_gets(
        self, sidecar_cls, idx, h5file, monkeypatch
    ):
        """The process-global fetch semaphore caps in-flight ioRequest calls
        at the budget no matter how wide the per-read pool is (issue #5 item
        2): workers=32 over many chunks, budget shrunk to 4 -- peak observed
        concurrency must never exceed 4, and bytes stay identical."""
        import threading
        import time

        zb = sys.modules["h5coro_hidefix.zagg_backend"]
        monkeypatch.setattr(zb, "_FETCH_SEMAPHORE", threading.BoundedSemaphore(4))

        class _TrackingH5:
            resource = str(h5file)
            lock = threading.Lock()
            active = 0
            peak = 0

            @classmethod
            def ioRequest(cls, pos, size, caching=True, prefetch=False):  # noqa: N802
                with cls.lock:
                    cls.active += 1
                    cls.peak = max(cls.peak, cls.active)
                time.sleep(0.005)
                try:
                    with open(h5file, "rb") as f:
                        f.seek(pos)
                        return f.read(size)
                finally:
                    with cls.lock:
                        cls.active -= 1

        # Post-coalescing (PR #4), a real full read merges to ~1 span, which
        # would make this test vacuous -- so exercise _fetch_chunks directly
        # with synthetic ranges spaced > _COALESCE_GAP apart (unmergeable),
        # mapped back to real file bytes by the driver.
        from h5coro_hidefix.zagg_backend import _fetch_chunks

        vidx = Index(str(h5file))
        a, s, _ = vidx.read_plan(DSETS[0], None, None)
        real0, size0 = int(a[0]), int(s[0])
        gap = 2 * 1024 * 1024
        n = 12
        f_addrs = [real0 + k * gap for k in range(n)]
        f_sizes = [size0] * n

        class _MappedTrackingH5(_TrackingH5):
            @classmethod
            def ioRequest(cls, pos, size, caching=True, prefetch=False):  # noqa: N802
                return super().ioRequest(real0 + (pos - real0) % gap, size)

        bufs = _fetch_chunks(_MappedTrackingH5, f_addrs, f_sizes, 32)
        with open(h5file, "rb") as f:
            f.seek(real0)
            expect = f.read(size0)
        assert all(bytes(b) == expect for b in bufs)
        assert len(bufs) == n
        # classmethod counters bind to the SUBCLASS via cls -- assert there.
        assert _MappedTrackingH5.peak <= 4
        assert _MappedTrackingH5.peak >= 2  # the pool did run fetches concurrently

    def test_fetch_budget_contention_across_read_fns(
        self, sidecar_cls, idx, h5file, monkeypatch
    ):
        """Two read_fns contending for a budget of 2 (two threads, different
        datasets) both complete byte-identical -- the semaphore is only ever
        held around the GET itself, so contention cannot deadlock."""
        import threading

        zb = sys.modules["h5coro_hidefix.zagg_backend"]
        monkeypatch.setattr(zb, "_FETCH_SEMAPHORE", threading.BoundedSemaphore(2))

        class _FakeH5:
            resource = str(h5file)

            @staticmethod
            def ioRequest(pos, size, caching=True, prefetch=False):  # noqa: N802
                with open(h5file, "rb") as f:
                    f.seek(pos)
                    return f.read(size)

        backend = sidecar_cls(store="unused")
        cols = _manifest_columns(idx, DSETS)
        vidx = Index.from_chunks(h5file, datasets_from_manifest(cols))
        results, errors = {}, []

        def read(path):
            try:
                results[path] = backend._read_fn_for(vidx, _FakeH5, workers=8)(path)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=read, args=(p,)) for p in DSETS[:2]]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert not any(t.is_alive() for t in threads)  # no deadlock
        assert not errors
        for path in DSETS[:2]:
            assert results[path].tobytes() == idx.read(path).tobytes()

    def test_fetch_budget_env_override(self, sidecar_cls, monkeypatch):
        """ZAGG_HIDEFIX_FETCH_BUDGET is parsed defensively: positive ints
        win, anything else falls back to the module default."""
        zb = sys.modules["h5coro_hidefix.zagg_backend"]
        monkeypatch.delenv("ZAGG_HIDEFIX_FETCH_BUDGET", raising=False)
        assert zb._fetch_budget() == zb._FETCH_BUDGET
        monkeypatch.setenv("ZAGG_HIDEFIX_FETCH_BUDGET", "128")
        assert zb._fetch_budget() == 128
        for bad in ("0", "-3", "eight", "2.5", ""):
            monkeypatch.setenv("ZAGG_HIDEFIX_FETCH_BUDGET", bad)
            assert zb._fetch_budget() == zb._FETCH_BUDGET

    def test_none_buffer_surfaces_as_os_error(self, sidecar_cls, idx, h5file):
        """h5coro drivers swallow exceptions and return None on failed ranged
        reads; that must raise OSError, not fail inside the decoder with a
        buffer-type error (zagg PR #173 review lesson)."""
        class _FlakyH5:
            resource = str(h5file)

            @staticmethod
            def ioRequest(pos, size, caching=True, prefetch=False):  # noqa: N802
                return None

        backend = sidecar_cls(store="unused")
        cols = _manifest_columns(idx, DSETS)
        vidx = Index.from_chunks(h5file, datasets_from_manifest(cols))
        read_fn = backend._read_fn_for(vidx, _FlakyH5, workers=4)
        # Full read: many covering chunks, so the POOLED branch's mid-stream
        # re-raise (pool.map) is what gets exercised, not the n <= 1 serial
        # short-circuit (review finding on this PR).
        with pytest.raises(OSError, match="ranged read failed"):
            read_fn(DSETS[0])
        # Single-chunk span: the serial branch raises identically.
        with pytest.raises(OSError, match="ranged read failed"):
            read_fn(DSETS[0], [(0, 10)])

    def _stub_read_module(self, monkeypatch, with_seam=True):
        """Install a fake ``zagg.processing.read`` capturing the route taken.

        ``with_seam=True`` mirrors zagg >= 0.15 (``_read_group_full`` accepts
        ``read_fn``) at the #374 protocol (``io_stats`` on every route,
        stamped with a route-distinct ``obs_read`` so tests can tell which
        route counted); ``False`` mirrors an older zagg (no seam parameter,
        no ``io_stats``).
        """
        import sys
        import types

        calls = {}
        read_mod = types.ModuleType("zagg.processing.read")

        def _stamp(io_stats, n):
            # zagg's _record_obs_read, verbatim semantics: additive, and only
            # ever touched when a sink was passed.
            if io_stats is not None:
                io_stats["obs_read"] = io_stats.get("obs_read", 0) + n

        def _planned_read_group(
            h5obj, group, ds, shard_key, grid, arrow=False, read_fn=None, io_stats=None
        ):
            calls["route"] = "planned"
            calls["read_fn"] = read_fn
            calls["io_stats"] = io_stats
            _stamp(io_stats, 111)
            return "planned-sentinel"

        def _validate_planned_config(ds):
            pass

        if with_seam:

            def _read_group_full(
                h5obj, group, ds, shard_key, grid, arrow=False, read_fn=None, io_stats=None
            ):
                calls["route"] = "full"
                calls["read_fn"] = read_fn
                calls["io_stats"] = io_stats
                _stamp(io_stats, 222)
                return "full-sentinel"
        else:

            def _read_group_full(h5obj, group, ds, shard_key, grid, arrow=False):
                calls["route"] = "full-legacy"
                return "full-legacy-sentinel"

        def _read_group(
            h5obj, group, ds, shard_key, grid, arrow=False, granule_url=None, io_stats=None
        ):
            calls["route"] = "fallback"
            calls["io_stats"] = io_stats
            _stamp(io_stats, 333)
            return "fallback-sentinel"

        read_mod._planned_read_group = _planned_read_group
        read_mod._validate_planned_config = _validate_planned_config
        read_mod._read_group_full = _read_group_full
        proc_mod = types.ModuleType("zagg.processing")
        proc_mod.read = read_mod
        proc_mod._read_group = _read_group
        monkeypatch.setitem(sys.modules, "zagg.processing", proc_mod)
        monkeypatch.setitem(sys.modules, "zagg.processing.read", read_mod)
        return calls

    def test_flat_source_routes_to_full_read_seam(
        self, sidecar_cls, idx, h5file, monkeypatch, tmp_path
    ):
        """A read-plan-less (flat) data source takes the compiled full-read
        route (zagg >= 0.15 seam), with a working read_fn attached."""
        from pathlib import Path

        calls = self._stub_read_module(monkeypatch, with_seam=True)

        class _FakeH5:
            resource = str(h5file)

            @staticmethod
            def ioRequest(pos, size, caching=True, prefetch=False):  # noqa: N802
                with open(h5file, "rb") as f:
                    f.seek(pos)
                    return f.read(size)

        backend = sidecar_cls(store=str(tmp_path))
        # Pre-seed the per-granule cache: manifest fetch (obstore) is covered
        # by the parquet round-trip tests; this test pins the ROUTING.
        cols = _manifest_columns(idx, DSETS)
        vidx = Index.from_chunks(str(h5file), datasets_from_manifest(cols))
        backend._cache[Path(str(h5file)).stem] = vidx
        out = backend.read_group(_FakeH5, "gt1l", {}, 1, grid=None)
        assert out == "full-sentinel"
        assert calls["route"] == "full"
        got = calls["read_fn"]("/gt1l/heights/h_ph", [(5, 800)])
        assert got.tobytes() == idx.read("/gt1l/heights/h_ph", 5, 800).tobytes()

    def test_flat_source_on_old_zagg_is_actionable(
        self, sidecar_cls, idx, h5file, monkeypatch, tmp_path
    ):
        """Against a pre-seam zagg (no read_fn on _read_group_full), a flat
        source fails loudly with the upgrade path, never silently degrades."""
        self._stub_read_module(monkeypatch, with_seam=False)
        backend = sidecar_cls(store=str(tmp_path))
        with pytest.raises(ValueError, match="requires zagg >= 0.15"):
            backend.read_group(object(), "gt1l", {}, 1, grid=None)

    def test_worker_kwarg_set_accepted(self, sidecar_cls, monkeypatch, tmp_path):
        """The exact kwarg set zagg's worker builds for EVERY group read --
        ``{"arrow": ..., "io_stats": ...}``, forwarded unconditionally since
        zagg issue #374 -- must be accepted on both routes. The 0.3.1
        signature lacked ``io_stats``, so every sidecar-path group read under
        such a zagg raised TypeError (396 raised group reads, obs=0, in
        zagg's merge benchmark run 31445198494). The counts land in the
        caller's dict with zagg's additive ``obs_read`` semantics."""
        self._stub_read_module(monkeypatch, with_seam=True)
        backend = sidecar_cls(store=str(tmp_path))
        h5obj = types.SimpleNamespace(resource="s3://bucket/GRANULE_A.h5")
        backend._cache["GRANULE_A"] = object()  # read_fn is never invoked here
        read_kwargs = {"arrow": False, "io_stats": {}}
        ds = {"read_plan": {"spatial_index": "segments"}}
        out = backend.read_group(h5obj, "gt1l", ds, 1, None, **read_kwargs)
        assert out == "planned-sentinel"
        assert read_kwargs["io_stats"] == {"obs_read": 111}
        read_kwargs = {"arrow": False, "io_stats": {}}
        out = backend.read_group(h5obj, "gt1l", {}, 1, None, **read_kwargs)
        assert out == "full-sentinel"
        assert read_kwargs["io_stats"] == {"obs_read": 222}
        # One dict per granule accumulates across its group reads (the
        # worker's fold expects a running total, not per-group values).
        io_stats = {}
        for _ in range(2):
            backend.read_group(h5obj, "gt1l", ds, 1, None, arrow=False, io_stats=io_stats)
        assert io_stats == {"obs_read": 222}

    def test_io_stats_none_stays_no_op(self, sidecar_cls, monkeypatch, tmp_path):
        """``io_stats=None`` (default) forwards NOTHING downstream -- the
        routes see ``None`` and behavior is unchanged. This is the
        cross-package compat gate: a pre-#374 zagg (routes without the
        parameter) never passes the kwarg, and we never volunteer it."""
        calls = self._stub_read_module(monkeypatch, with_seam=True)
        backend = sidecar_cls(store=str(tmp_path))
        h5obj = types.SimpleNamespace(resource="s3://bucket/GRANULE_A.h5")
        backend._cache["GRANULE_A"] = object()
        ds = {"read_plan": {"spatial_index": "segments"}}
        assert backend.read_group(h5obj, "gt1l", ds, 1, None) == "planned-sentinel"
        assert calls["io_stats"] is None
        assert backend.read_group(h5obj, "gt1l", {}, 1, None, arrow=True) == "full-sentinel"
        assert calls["io_stats"] is None

    def test_granule_miss_fallback_forwards_io_stats(self, sidecar_cls, monkeypatch, tmp_path):
        """on_miss: fallback delegates the whole group read to zagg's
        hierarchical route, which does its own ``obs_read`` counting -- the
        sink must ride along (and stay un-forwarded when ``None``)."""
        calls = self._stub_read_module(monkeypatch, with_seam=True)
        backend = sidecar_cls(store=str(tmp_path))
        h5obj = types.SimpleNamespace(resource="s3://bucket/GRANULE_B.h5")
        backend._cache["GRANULE_B"] = None  # the store does not cover it
        ds = {"read_plan": {"spatial_index": "segments"}}
        io_stats = {}
        out = backend.read_group(h5obj, "gt1l", ds, 1, None, arrow=False, io_stats=io_stats)
        assert out == "fallback-sentinel"
        assert io_stats == {"obs_read": 333}
        assert backend.read_group(h5obj, "gt1l", ds, 1, None) == "fallback-sentinel"
        assert calls["io_stats"] is None

    def test_build_miss_forwards_io_stats(self, sidecar_cls, monkeypatch, tmp_path):
        """on_miss: build delegates to the inline write-back backend, whose
        ``read_group`` counts ``obs_read`` itself since zagg issue #374."""
        self._stub_read_module(monkeypatch, with_seam=True)

        class _Inline:
            def __init__(self, write_back=False, store=None):
                pass

            def read_group(self, h5obj, group, ds, shard_key, grid, arrow=False, io_stats=None):
                if io_stats is not None:
                    io_stats["obs_read"] = io_stats.get("obs_read", 0) + 444
                return "built-sentinel"

        inline_mod = types.ModuleType("zagg.index.inline")
        inline_mod.InlineIndex = _Inline
        monkeypatch.setitem(sys.modules, "zagg.index.inline", inline_mod)
        backend = sidecar_cls(store=str(tmp_path), on_miss="build")
        h5obj = types.SimpleNamespace(resource="s3://bucket/GRANULE_B.h5")
        backend._cache["GRANULE_B"] = None
        ds = {"read_plan": {"spatial_index": "segments"}}
        io_stats = {}
        out = backend.read_group(h5obj, "gt1l", ds, 1, None, arrow=False, io_stats=io_stats)
        assert out == "built-sentinel"
        assert io_stats == {"obs_read": 444}

    def test_dataset_miss_counts_group_once(self, sidecar_cls, monkeypatch, tmp_path):
        """A _ManifestMiss can fire AFTER the route already counted decoded
        rows (coordinates decode before the missing variable is asked for),
        and the miss delegate re-reads the whole group. The partial count
        must be discarded -- the group lands in ``obs_read`` exactly once,
        with the fallback's count, matching the hierarchical baseline."""
        from h5coro_hidefix.zagg_backend import _ManifestMiss

        self._stub_read_module(monkeypatch, with_seam=True)
        read_mod = sys.modules["zagg.processing.read"]

        def _stamp_then_miss(
            h5obj, group, ds, shard_key, grid, arrow=False, read_fn=None, io_stats=None
        ):
            if io_stats is not None:
                io_stats["obs_read"] = io_stats.get("obs_read", 0) + 111
            raise _ManifestMiss("/gt1l/heights/h_ph")

        read_mod._planned_read_group = _stamp_then_miss
        backend = sidecar_cls(store=str(tmp_path))
        h5obj = types.SimpleNamespace(resource="s3://bucket/GRANULE_A.h5")
        backend._cache["GRANULE_A"] = object()
        ds = {"read_plan": {"spatial_index": "segments"}}
        io_stats = {}
        out = backend.read_group(h5obj, "gt1l", ds, 1, None, arrow=False, io_stats=io_stats)
        assert out == "fallback-sentinel"
        assert io_stats == {"obs_read": 333}  # 111 from the aborted route discarded

    def test_build_delegate_constructed_once_under_concurrent_misses(
        self, sidecar_cls, monkeypatch, tmp_path
    ):
        """on_miss: build under concurrent granule reads (zagg PR #183's
        threaded worker): two simultaneously-missing granules must share
        exactly ONE inline write-back delegate. The unguarded lazy init
        constructed two; the loser's pending chunk maps were never drained
        by finish_granule, so its manifest went silently sparse."""
        import threading

        self._stub_read_module(monkeypatch, with_seam=True)

        constructed = []
        barrier = threading.Barrier(2)

        class _SlowInlineIndex:
            """Stands in for zagg.index.inline.InlineIndex. The barrier
            parks the first constructor, so a second thread that also
            reaches the ``_inline is None`` branch (the unguarded race)
            provably lands inside ``__init__`` too and both constructions
            are recorded. Under the lock exactly one thread enters; its
            barrier times out, breaks, and construction proceeds alone."""

            def __init__(self, write_back=False, store=None):
                try:
                    barrier.wait(timeout=1.0)
                except threading.BrokenBarrierError:
                    pass
                constructed.append(self)
                self.read_calls = []
                self.finished = []

            def read_group(self, h5obj, group, ds, shard_key, grid, arrow=False):
                self.read_calls.append(str(h5obj.resource))
                return "built-sentinel"

            def finish_granule(self, h5obj, granule_url):
                self.finished.append(granule_url)

        inline_mod = types.ModuleType("zagg.index.inline")
        inline_mod.InlineIndex = _SlowInlineIndex
        monkeypatch.setitem(sys.modules, "zagg.index.inline", inline_mod)

        gids = ["ATL03_GRANULE_A_007_01", "ATL03_GRANULE_B_007_01"]
        urls = [f"s3://bucket/{g}.h5" for g in gids]
        h5objs = [types.SimpleNamespace(resource=u) for u in urls]
        backend = sidecar_cls(store=str(tmp_path), on_miss="build")
        for g in gids:
            backend._cache[g] = None  # the store covers neither granule

        ds = {"read_plan": {"spatial_index": "segments"}}
        results, errors = [None, None], []

        def read(i):
            try:
                results[i] = backend.read_group(h5objs[i], "gt1l", ds, 1, grid=None)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=read, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert results == ["built-sentinel", "built-sentinel"]
        # Exactly one delegate, and both threads read through that same one.
        assert len(constructed) == 1
        delegate = constructed[0]
        assert backend._inline is delegate
        assert sorted(delegate.read_calls) == sorted(urls)
        # finish_granule forwards to the shared delegate for both granules.
        for h5, url in zip(h5objs, urls):
            backend.finish_granule(h5, url)
        assert sorted(delegate.finished) == sorted(urls)

    def test_coalesced_reads_byte_identical(self, sidecar_cls, idx, h5file):
        """Coalesced fetches (any workers width) must equal direct Index
        reads byte-for-byte on full reads and multi-chunk hyperslabs --
        slicing chunks back out of merged spans is invisible to the decoder."""

        class _FakeH5:
            resource = str(h5file)

            @staticmethod
            def ioRequest(pos, size, caching=True, prefetch=False):  # noqa: N802
                with open(h5file, "rb") as f:
                    f.seek(pos)
                    return f.read(size)

        backend = sidecar_cls(store="unused")
        cols = _manifest_columns(idx, DSETS)
        vidx = Index.from_chunks(h5file, datasets_from_manifest(cols))
        for workers in (1, 8):
            read_fn = backend._read_fn_for(vidx, _FakeH5, workers=workers)
            for path in DSETS[:2]:
                assert read_fn(path).tobytes() == idx.read(path).tobytes()
                hs = [(5, 800), (500, 3500), (2500, 2501)]
                expect = np.concatenate([idx.read(path, s, e) for s, e in hs])
                assert read_fn(path, hs).tobytes() == expect.tobytes()

    def test_coalescing_reduces_get_count(self, sidecar_cls, idx, h5file):
        """Adjacent covering chunks must merge into a handful of GETs: a full
        read of the 10-chunk gzip dataset previously cost 10 round trips."""
        import threading

        class _CountingH5:
            resource = str(h5file)
            calls: list = []
            lock = threading.Lock()

            @classmethod
            def ioRequest(cls, pos, size, caching=True, prefetch=False):  # noqa: N802
                with cls.lock:
                    cls.calls.append((pos, size))
                with open(h5file, "rb") as f:
                    f.seek(pos)
                    return f.read(size)

        backend = sidecar_cls(store="unused")
        cols = _manifest_columns(idx, DSETS)
        vidx = Index.from_chunks(h5file, datasets_from_manifest(cols))
        read_fn = backend._read_fn_for(vidx, _CountingH5, workers=8)
        path = "/gt1l/heights/h_ph"
        addrs, sizes, _ = vidx.read_plan(path, None, None)
        assert len(addrs) == 10  # 10_000 elems / 1_000-elem chunks
        assert read_fn(path).tobytes() == idx.read(path).tobytes()
        assert len(_CountingH5.calls) <= 2
        # Every issued GET stays within the coalescing span cap.
        from h5coro_hidefix.zagg_backend import _COALESCE_MAX_SPAN

        assert all(s <= _COALESCE_MAX_SPAN for _, s in _CountingH5.calls)

    def test_cross_span_slicing_byte_identical(self, idx, h5file):
        """5 unsorted chunk ranges split by a >1 MiB gap into 2 spans: the
        per-chunk slices must be byte-identical at workers 1 and 4 (review
        finding, PR #4: no prior test crossed a span split with real bytes)."""
        from h5coro_hidefix.zagg_backend import _fetch_chunks

        name = "/gt1l/heights/h_ph"
        vidx = Index(str(h5file))
        a, s, _ = vidx.read_plan(name, None, None)
        # Fabricate a far-away second span by re-reading the same chunks with
        # a synthetic gap: fetch real chunk 0..2 plus chunk 0..1 again shifted
        # through a fake driver that maps the shifted addresses back.
        base = [(int(x), int(y)) for x, y in zip(a, s)]
        gap = 2 * 1024 * 1024
        fake_ranges = base[:3] + [(addr + gap, size) for addr, size in base[:2]]
        import random

        rng = random.Random(7)
        order = list(range(len(fake_ranges)))
        rng.shuffle(order)
        shuffled = [fake_ranges[i] for i in order]

        class _MappedH5:
            @staticmethod
            def ioRequest(pos, size, caching=True, prefetch=False):  # noqa: N802
                real = pos - gap if pos >= base[0][0] + gap else pos
                with open(h5file, "rb") as f:
                    f.seek(real)
                    return f.read(size)

        f_addrs = [r[0] for r in shuffled]
        f_sizes = [r[1] for r in shuffled]
        serial = _fetch_chunks(_MappedH5, f_addrs, f_sizes, 1)
        pooled = _fetch_chunks(_MappedH5, f_addrs, f_sizes, 4)
        assert [bytes(x) for x in pooled] == [bytes(x) for x in serial]
        with open(h5file, "rb") as f:
            for (addr, size), got in zip(shuffled, serial):
                f.seek(addr - gap if addr >= base[0][0] + gap else addr)
                assert bytes(got) == f.read(size)

    def test_short_span_return_surfaces_as_os_error(self, idx, h5file):
        """A driver returning FEWER bytes than requested is transient I/O and
        must raise OSError at the fetch, not a decode-shaped length error
        from read_from_buffers (review finding, PR #4)."""
        class _TruncatingH5:
            @staticmethod
            def ioRequest(pos, size, caching=True, prefetch=False):  # noqa: N802
                with open(h5file, "rb") as f:
                    f.seek(pos)
                    return f.read(max(0, size - 13))

        from h5coro_hidefix.zagg_backend import _fetch_chunks

        vidx = Index(str(h5file))
        a, s, _ = vidx.read_plan("/gt1l/heights/h_ph", None, None)
        with pytest.raises(OSError, match="ranged read failed"):
            _fetch_chunks(_TruncatingH5, [int(x) for x in a], [int(y) for y in s], 4)

    def test_merge_exact_max_span_boundary(self):
        """merged_end - start == MAX_SPAN merges; one byte more splits
        (review finding, PR #4: the caps test only exercised the gap cap)."""
        from h5coro_hidefix.zagg_backend import _COALESCE_MAX_SPAN, _merge_ranges

        half = _COALESCE_MAX_SPAN // 2
        spans, _ = _merge_ranges([0, half], [half, half])
        assert len(spans) == 1
        spans, _ = _merge_ranges([0, half], [half, half + 1])
        assert len(spans) == 2

    def test_fetch_workers_validation(self):
        from h5coro_hidefix.zagg_backend import _fetch_workers

        assert _fetch_workers({}) == 8
        assert _fetch_workers(None) == 8
        assert _fetch_workers({"read_workers": 3}) == 3
        for bad in (0, -1, True, "eight", 2.5):
            with pytest.raises(ValueError, match="read_workers"):
                _fetch_workers({"read_workers": bad})

    def test_read_fn_missing_dataset_raises_miss(self, sidecar_cls, idx, h5file):
        from h5coro_hidefix.zagg_backend import _ManifestMiss

        backend = sidecar_cls(store="unused")
        cols = _manifest_columns(idx, DSETS[:1])
        vidx = Index.from_chunks(h5file, datasets_from_manifest(cols))
        read_fn = backend._read_fn_for(vidx, None)
        with pytest.raises(_ManifestMiss):
            read_fn("/not/in/manifest", [(0, 1)])

    def test_granule_id_derivation(self, sidecar_cls):
        from h5coro_hidefix.zagg_backend import _granule_id

        gid = "ATL03_20190105163308_01260202_007_01"
        assert _granule_id(f"s3://bucket/prefix/{gid}.h5") == gid
        assert _granule_id(f"https://host/path/{gid}.h5?A-userid=x") == gid
        assert _granule_id(f"/local/dir/{gid}.h5") == gid


class TestFetchChunkCoalescing:
    """Direct ``_fetch_chunks`` behavior against a synthetic byte blob."""

    @staticmethod
    def _fake(blob, calls=None):
        class _Fake:
            @staticmethod
            def ioRequest(pos, size, caching=True, prefetch=False):  # noqa: N802
                if calls is not None:
                    calls.append((pos, size))
                return blob[pos : pos + size]

        return _Fake

    def test_unsorted_duplicate_overlapping_ranges(self):
        """Ranges arrive in chunk-index order, not file order; duplicates and
        ranges inside an already-merged span are served from it. Buffers come
        back in INPUT order regardless."""
        from h5coro_hidefix.zagg_backend import _fetch_chunks

        rng = np.random.default_rng(7)
        blob = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
        addrs = [3000, 0, 100, 100, 50, 2000]  # unsorted + duplicate + overlap
        sizes = [500, 100, 200, 200, 100, 300]
        for workers in (1, 4):
            calls: list = []
            bufs = _fetch_chunks(self._fake(blob, calls), addrs, sizes, workers)
            assert [bytes(b) for b in bufs] == [
                blob[a : a + s] for a, s in zip(addrs, sizes)
            ]
            # 4 KiB total span, gaps well under 1 MiB: everything is one GET.
            assert len(calls) == 1

    def test_gap_and_span_caps_split_spans(self):
        from h5coro_hidefix.zagg_backend import (
            _COALESCE_GAP,
            _COALESCE_MAX_SPAN,
            _merge_ranges,
        )

        # A gap over _COALESCE_GAP starts a new span.
        spans, assign = _merge_ranges([0, _COALESCE_GAP + 200], [100, 100])
        assert len(spans) == 2 and assign == [0, 1]
        # A merge that would exceed _COALESCE_MAX_SPAN starts a new span.
        big = _COALESCE_MAX_SPAN - 50
        spans, assign = _merge_ranges([0, big], [big, 100])
        assert len(spans) == 2 and assign == [0, 1]
        # At exactly the caps, the merge happens.
        spans, _ = _merge_ranges([0, 100 + _COALESCE_GAP], [100, 100])
        assert len(spans) == 1

    def test_none_span_surfaces_as_os_error(self):
        """A driver returning None for a MERGED span still raises OSError,
        serial and pooled alike."""
        from h5coro_hidefix.zagg_backend import _fetch_chunks

        class _Flaky:
            @staticmethod
            def ioRequest(pos, size, caching=True, prefetch=False):  # noqa: N802
                return None

        # Adjacent ranges -> one merged span; distant ranges -> pooled spans.
        for addrs, workers in ([0, 100, 200], 1), ([0, 100, 200], 4), ([0, 10**8], 4):
            with pytest.raises(OSError, match="ranged read failed"):
                _fetch_chunks(_Flaky, addrs, [100] * len(addrs), workers)

    def test_memoryview_slices_accepted_by_decoder(self, idx, h5file):
        """Pins the slice type _fetch_chunks emits: read_from_buffers must
        accept zero-copy memoryview slices of a span buffer (extract_buffers
        normalizes any bytes-like via the buffer protocol)."""
        path = "/gt1l/heights/h_ph"
        addrs, sizes, _ = idx.read_plan(path, None, None)
        with open(h5file, "rb") as f:
            blob = f.read()
        bufs = [memoryview(blob)[int(a) : int(a) + int(s)] for a, s in zip(addrs, sizes)]
        assert all(isinstance(b, memoryview) for b in bufs)
        got = idx.read_from_buffers(path, bufs, None, None)
        assert got.tobytes() == idx.read(path).tobytes()
