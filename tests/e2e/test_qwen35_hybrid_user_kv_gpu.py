# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare Qwen3.5 Beam search on a saved user history with a full Prefill."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import pytest

from tests.e2e.test_qwen35_hybrid_prefill_gpu import _engine_args
from tests.helpers.beam_decode_replay import check_decode_replay, record_decode_graphs

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]

_Operation = Literal["populate", "reuse"]
_WIDTH = 20
_GRID = 64
# Histories shorter than, equal to, and longer than one 576-token native block.
_HISTORIES = (64, 500, 576, 1024, 1152, 3000)
# One token takes a full Prefill. The longest suffix crosses a block boundary.
_SUFFIXES = (1, 2, 64, 700)
# A full Prefill of the longest history exceeds the last bucket and runs eagerly.
_BUCKETS = (64, 128, 1024, 2048)


def _cases() -> list[tuple[str, int, list[int], _Operation, int]]:
    """Return (uid, history length, prompt, operation, expected cached tokens)."""
    import random

    rng = random.Random(0)
    cases: list[tuple[str, int, list[int], _Operation, int]] = []
    for length in _HISTORIES:
        history = [rng.randrange(1000, 100000) for _ in range(length)]
        saved = length // _GRID * _GRID
        for i, suffix in enumerate((33, *_SUFFIXES, 64)):
            prompt = history + [rng.randrange(1000, 100000) for _ in range(suffix)]
            hit = saved if i and len(prompt) - saved >= 2 else 0
            cases.append((f"user-{length}", length, prompt, "reuse" if i else "populate", hit))
            if i == 0 and length == 576:
                # A prompt ending on the saved boundary can export only 512.
                # It still runs full Prefill and the next hit must retain 576.
                cases.append((f"user-{length}", length, history, "populate", 0))
    # Come back to earlier users after other requests used the block pool.
    cases.extend(case for case in cases[:12] if case[3] == "reuse")
    uid, length, prompt, _, _ = next(case for case in cases if case[1] == 576)
    # After a hit, fill the last bucket exactly, then exceed it by one token.
    for suffix in (_BUCKETS[-1], _BUCKETS[-1] + 1):
        longer = prompt[:length] + [rng.randrange(1000, 100000) for _ in range(suffix)]
        cases.append((uid, length, longer, "reuse", length))
    # Miss with an unknown user, then save and reuse a longer history of this user.
    cases.append(("user-new", length, prompt, "reuse", 0))
    history = prompt[:length] + [rng.randrange(1000, 100000) for _ in range(1000)]
    prompt = history + [rng.randrange(1000, 100000) for _ in range(64)]
    saved = len(history) // _GRID * _GRID
    # Only the shorter history of this user is saved, so this request misses too.
    cases.append((uid, len(history), prompt, "reuse", 0))
    cases.append((uid, len(history), prompt, "populate", 0))
    cases.append((uid, len(history), prompt, "reuse", saved))
    return cases


@contextmanager
def _check_capture_slots() -> Iterator[None]:
    """Check that Prefill capture gives each dummy row its own slot and spares the null block."""
    import torch

    from vllm_gr.v1.worker.cuda.v2.gdn_prefill import GDNCaptureState
    from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
        GRPrefillCudaGraphManager,
    )

    capture = GRPrefillCudaGraphManager.capture
    prepare = GDNCaptureState.prepare_attn
    long_rows: list[bool] = []

    def checked_capture(manager: Any, *args: Any, **kwargs: Any) -> None:
        mapping = manager.runner._gr_beam_kv_cache_mapping
        layers = manager.runner.compilation_config.static_forward_context
        gdn = [e for e in mapping.layers if e.kv_cache_group_id != mapping.full_attention_group_id]
        groups = manager.runner.kv_cache_config.kv_cache_groups
        block_size = groups[gdn[0].kv_cache_group_id].block_size

        def checked_prepare(state: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
            metadata = prepare(state, batch, *args, **kwargs)
            for layer in gdn:
                # Native code resolves these slots from the block table.
                slots = metadata[layer.layer_name].prefill_state_indices.tolist()
                assert 0 not in slots and len(set(slots)) == batch.num_reqs, slots
            shortest = int(batch.seq_lens[: batch.num_reqs].min())
            long_rows.append(batch.num_reqs > 1 and shortest > block_size)
            return metadata

        null_states = [state[0] for layer in gdn for state in layers[layer.layer_name].kv_cache]
        saved = [state.clone() for state in null_states]
        # The null block starts at zero. Fill it with ones to also catch a stray write of zeros.
        for state in null_states:
            state.fill_(1)
        with patch.object(GDNCaptureState, "prepare_attn", checked_prepare):
            capture(manager, *args, **kwargs)
        torch.accelerator.synchronize()
        intact = [bool((state == 1).all()) for state in null_states]
        for state, original in zip(null_states, saved, strict=True):
            state.copy_(original)
        assert all(intact), "Prefill capture wrote to the null block"

    with patch.object(GRPrefillCudaGraphManager, "capture", checked_capture):
        yield
    # Only a dummy prompt longer than one block can resolve to a later column.
    assert any(long_rows)


@contextmanager
def _check_prefill_replay(llm: Any, query: int) -> Iterator[None]:
    """Require the smallest graph that fits the computed tokens, or an eager Prefill."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
    manager = worker.model_runner.cudagraph_manager
    entries = manager.breakable_cg_runner.entries
    captures = {key.num_tokens: entry.capture for key, entry in entries.items()}
    assert set(captures) == set(_BUCKETS)
    assert not manager.graphs  # Batch-invariant mode turns off FULL Prefill for GDN.
    bucket = next((size for size in _BUCKETS if size >= query), None)
    if bucket is None:
        expected = BatchExecutionDescriptor(CUDAGraphMode.NONE, query, 1)
    else:
        expected = BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, bucket, None)
    dispatch = manager.dispatch
    replay = BreakableCUDAGraphCapture.replay
    descriptors: list[Any] = []
    launches: list[Any] = []

    def observe_dispatch(*args: Any, **kwargs: Any) -> Any:
        descriptors.append(dispatch(*args, **kwargs))
        return descriptors[-1]

    def launch(graph: Any) -> None:
        replay(graph)
        launches.append(graph)

    with (
        patch.object(manager, "dispatch", observe_dispatch),
        patch.object(BreakableCUDAGraphCapture, "replay", launch),
    ):
        yield
    assert descriptors == [expected], (query, descriptors)
    assert launches == ([] if bucket is None else [captures[bucket]]), query


@contextmanager
def _check_graph_request(
    llm: Any, query: int, widths: tuple[int, ...], decode_graphs: Any
) -> Iterator[None]:
    """Check both graph paths of one request. All graphs are captured at startup."""
    import torch

    with (
        patch.object(
            torch.cuda.CUDAGraph, "capture_begin", side_effect=AssertionError("online capture")
        ),
        _check_prefill_replay(llm, query),
        check_decode_replay(1, widths, len(widths), decode_graphs),
    ):
        yield


def _run(model_env: str, mode: str, path: Path) -> None:
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.user_kv import UserKVRef, history_token_digest

    managed = mode != "full"
    graphs = mode == "user_kv_graph"
    args = _engine_args(model_env)
    args.update(kv_cache_memory_bytes=3 * 1024**3, enable_prefix_caching=managed)
    gr: dict[str, Any] = dict(
        beam_width=[_WIDTH],
        candidate_width=[_WIDTH],
        beam_batch_sizes=[1],
        max_decode_steps=3,
        constraint_mode="none",
        prefix_policy="off",
        prefill_graph_enabled=graphs,
        beam_graph_enabled=graphs,
        worker_decision=True,
        dense_prefill="off",
    )
    if managed:
        # FlashInfer (H100) otherwise saves states only at native block boundaries.
        args["prefix_match_unit"] = _GRID
        gr["user_kv"] = dict(enabled=True, namespace="test", max_users=8, max_blocks=64)
    if graphs:
        # Two dummy rows share the largest bucket, and each is longer than one block.
        gr.update(
            beam_batch_sizes=[1, 2],
            prefill_token_buckets=list(_BUCKETS),
            decode_graph_widths=[5],
        )
        args.update(
            enforce_eager=False,
            compilation_config={"mode": 0, "cudagraph_mode": "FULL_AND_PIECEWISE"},
        )
    searches = [
        BeamSearchParams(
            beam_width=_WIDTH,
            max_tokens=3,
            ignore_eos=True,
            temperature=1.0,
            dynamic_beam_widths=widths,
            per_parent_beam_widths=candidates,
        )
        for widths, candidates in (
            (None, None),
            ([5, _WIDTH, 8], [5, 4, 2]),
            ([_WIDTH, 5, 7], [_WIDTH, 1, 2]),
        )
    ]
    results = []
    with (
        record_decode_graphs() as decode_graphs,
        _check_capture_slots() if graphs else nullcontext(),
        GRLLM(**args, attention_config={"backend": "CUSTOM"}, gr=gr) as llm,
    ):
        dispatched: list[tuple[int, int]] = []
        populated: set[tuple[str, int]] = set()
        if managed:
            cache = llm.llm_engine.engine_core.engine_core.scheduler._gr_user_kv_cache
            assert cache.layout.alignment == _GRID
            record_hit = cache.record_hit

            def record(state: Any) -> None:
                # Observe only the accepted Prefill after the native export check.
                record_hit(state)
                dispatched.append((state.computed_tokens, len(state.checkpoints)))

            cache.record_hit = record
        if graphs:
            shapes = {(size, width, 0) for size in (1, 2) for width in (5, _WIDTH)}
            assert set(decode_graphs) == shapes
        for uid, length, prompt, operation, expected in _cases():
            options: dict[str, Any] = {}
            if managed:
                digest = history_token_digest(prompt[:length])
                options["user_kv_refs"] = [UserKVRef(uid, f"v{length}", length, digest, operation)]
            # Rotate the first writer so each schedule exports a fresh GDN checkpoint.
            offset = length % len(searches)
            outputs = []
            query = len(prompt) - (expected if managed else 0)
            for params in searches[offset:] + searches[:offset]:
                widths = tuple(params.dynamic_beam_widths or [_WIDTH] * 3)
                with (
                    _check_graph_request(llm, query, widths, decode_graphs)
                    if graphs
                    else nullcontext()
                ):
                    (result,) = llm.beam_search(
                        [{"prompt_token_ids": prompt}],
                        params,
                        output_mode="full",
                        use_tqdm=False,
                        **options,
                    )
                if managed:
                    export = operation == "populate" and (uid, length) not in populated
                    groups = len(cache.layout.state_group_ids) if export else 0
                    assert dispatched == [(expected, groups)], (
                        uid,
                        len(prompt),
                        operation,
                        params.dynamic_beam_widths,
                        dispatched,
                    )
                    dispatched.clear()
                    if operation == "populate":
                        populated.add((uid, length))
                assert len(result.sequences) == widths[-1]
                outputs.append([[s.tokens[len(prompt) :], s.cum_logprob] for s in result.sequences])
            results.append(outputs)
    path.write_text(json.dumps(results))


@pytest.mark.timeout(1320)  # type: ignore[misc]
def test_qwen35_hybrid_user_kv(tmp_path: Path) -> None:
    model_env = "VLLM_GR_QWEN35_MODEL"
    if not os.environ.get(model_env):
        pytest.skip(f"Set {model_env} to the local Qwen3.5 checkpoint")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Qwen3.5 hybrid Beam requires CUDA")
    results = {}
    for mode in ("full", "user_kv", "user_kv_graph"):
        path = tmp_path / f"{mode}.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.e2e.test_qwen35_hybrid_user_kv_gpu",
                model_env,
                mode,
                str(path),
            ],
            env={
                **os.environ,
                "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                "VLLM_BATCH_INVARIANT": "1",
                # PIECEWISE Prefill needs it. Do not inherit 0 from the caller.
                "VLLM_USE_BREAKABLE_CUDAGRAPH": "1",
            },
            check=True,
            timeout=420,
        )
        results[mode] = json.loads(path.read_text())
    cases = _cases()
    assert {len(rows) for rows in results.values()} == {len(cases)}
    # Ordered item IDs and scores must be equal, not close.
    different = [
        (mode, uid, len(prompt), operation)
        for mode in ("user_kv", "user_kv_graph")
        for (uid, _, prompt, operation, _), full, reused in zip(
            cases, results["full"], results[mode], strict=True
        )
        if full != reused
    ]
    assert not different


if __name__ == "__main__":
    _run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
