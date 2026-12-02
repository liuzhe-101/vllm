# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Staging waiter semantics of LwdUcxBlockPool.

The send thread parks on a registered waiter instead of polling the pool:
release() must feed every waiter exactly one wake per freed block, reset()
must wake them all, and deregister must make a wake invisible to a
dropped waiter.
"""

from __future__ import annotations

from vllm.v1.lwd_comm.data_comm.ucx_pool import LwdUcxBlockPool


def _pool(n_blocks: int = 2) -> LwdUcxBlockPool:
    pool = LwdUcxBlockPool(n_blocks, 1024)
    pool.reset()
    return pool


def test_release_wakes_registered_waiter() -> None:
    pool = _pool(1)
    blk = pool.get(timeout=0)
    assert blk is not None

    waiter = pool.register_waiter()
    try:
        # Pool is empty: no wake yet.
        assert waiter.empty()

        pool.release(blk)
        assert not waiter.empty()
        # The block is visible to the woken taker.
        assert pool.get(timeout=0) is blk
    finally:
        pool.deregister_waiter(waiter)


def test_release_feeds_every_waiter_once() -> None:
    pool = _pool(1)
    blk = pool.get(timeout=0)

    first = pool.register_waiter()
    second = pool.register_waiter()
    try:
        pool.release(blk)
        assert not first.empty() and not second.empty()
        first.get(block=False)
        second.get(block=False)
    finally:
        pool.deregister_waiter(first)
        pool.deregister_waiter(second)


def test_reset_wakes_waiters() -> None:
    pool = _pool(2)
    # Drain the pool so reset has something to publish.
    first_blk = pool.get(timeout=0)
    second_blk = pool.get(timeout=0)
    assert first_blk is not None and second_blk is not None

    waiter = pool.register_waiter()
    try:
        pool.reset()
        assert not waiter.empty()
        # All blocks are back after reset.
        assert pool.qsize() == 2
    finally:
        pool.deregister_waiter(waiter)


def test_deregistered_waiter_receives_nothing() -> None:
    pool = _pool(1)
    blk = pool.get(timeout=0)

    waiter = pool.register_waiter()
    pool.deregister_waiter(waiter)
    pool.release(blk)
    assert waiter.empty()
