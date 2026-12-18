# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A transient fd exhaustion at adopt time must not kill the stats thread.

The stats socket is the first thing a freshly at-limit process is asked
to open; opening it once and letting the thread die on EMFILE silences
the connection's stats for good. The open retries instead, and stops
only when shutdown is requested.
"""

from __future__ import annotations

import pytest
import zmq

from vllm.v1.lwd_control.control_edge_scheduler import lwd_coord_client
from vllm.v1.lwd_control.control_edge_scheduler.lwd_coord_client import (
    LwdCoordClient,
)


def test_stats_socket_open_retries_a_transient_emfile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = LwdCoordClient(0, "tcp://127.0.0.1:15675")
    try:
        real_ctx = zmq.Context.instance()
        attempts: list[int] = []

        class _AtFdLimit:
            """First socket() call raises EMFILE — the state of a process
            that just ran out of file descriptors; later calls reach the
            real context."""

            def socket(self, kind: int) -> zmq.Socket:
                attempts.append(kind)
                if len(attempts) == 1:
                    raise zmq.ZMQError(zmq.EMFILE)
                return real_ctx.socket(kind)

        monkeypatch.setattr(
            zmq.Context, "instance", staticmethod(lambda: _AtFdLimit())
        )
        monkeypatch.setattr(lwd_coord_client, "_LWD_STATS_RETRY_S", 0.01)

        socket = client._open_stats_socket()

        assert attempts == [zmq.XSUB, zmq.XSUB]  # one failure, one retry
        assert socket is not None
        socket.close(0)

        # Shutdown requested meanwhile ends the retry loop instead of
        # spinning forever.
        client.shutdown()
        assert client._open_stats_socket() is None
        assert attempts == [zmq.XSUB, zmq.XSUB]
    finally:
        client.shutdown()
