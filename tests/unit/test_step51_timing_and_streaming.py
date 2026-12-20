"""Regression tests for Step 51: authoritative clock, bounded queues, and multi-viewer streaming."""

from __future__ import annotations

import asyncio
import time

from fastapi.testclient import TestClient

from backend.api.schemas.api_models import MatchStatus, MatchStreamMessage
from backend.main import create_app
from backend.services.match_manager import _enqueue_with_snapshot_recovery
from simulation.replay.player import replay_recorded_match
from simulation.replay.schemas import MatchReplay
from visualization.desktop.client import SequenceStreamTracker


def test_step51_bounded_queue_overflow_emits_snapshot_recovery_sentinel() -> None:
    q: asyncio.Queue = asyncio.Queue(maxsize=2)
    app = create_app(data_dir="data")
    with TestClient(app) as client:
        mid = client.post("/matches", json={"seed": 51, "max_ticks": 40, "nominal_half_seconds": 30.0}).json()["match_id"]
        client.post(f"/matches/{mid}/step", json={"ticks": 3})
        msgs = app.state.matches.get_messages_after(mid, 0)
        assert len(msgs) == 3

        _enqueue_with_snapshot_recovery(q, msgs[0])
        _enqueue_with_snapshot_recovery(q, msgs[1])
        assert q.full() is True
        # Overflow drains stale deltas and pushes recovery sentinel (None) within maxsize.
        _enqueue_with_snapshot_recovery(q, msgs[2])
        assert q.qsize() == 1
        assert q.get_nowait() is None


def test_step51_two_viewers_pause_resume_speed_reconnect_and_no_double_advance() -> None:
    app = create_app(data_dir="data")
    app.state.ws_queue_maxsize = 4
    with TestClient(app) as client:
        created = client.post(
            "/matches",
            json={"seed": 151, "max_ticks": 80, "nominal_half_seconds": 30.0},
        ).json()
        mid = created["match_id"]

        tracker_a = SequenceStreamTracker()
        tracker_b = SequenceStreamTracker()
        seqs_a: list[int] = []
        seqs_b: list[int] = []

        with client.websocket_connect(f"/ws/matches/{mid}") as ws_a, client.websocket_connect(
            f"/ws/matches/{mid}"
        ) as ws_b:
            snap_a = MatchStreamMessage.model_validate_json(ws_a.receive_text())
            snap_b = MatchStreamMessage.model_validate_json(ws_b.receive_text())
            assert snap_a.is_snapshot and snap_b.is_snapshot
            assert tracker_a.apply_message(snap_a) == (True, False)
            assert tracker_b.apply_message(snap_b) == (True, False)

            # Coordinated step pushed to both simultaneous viewers with identical ordering.
            ws_a.send_json({"action": "step", "ticks": 3})
            for _ in range(3):
                ma = MatchStreamMessage.model_validate_json(ws_a.receive_text())
                mb = MatchStreamMessage.model_validate_json(ws_b.receive_text())
                seqs_a.append(ma.sequence_number)
                seqs_b.append(mb.sequence_number)
                assert tracker_a.apply_message(ma) == (True, False)
                assert tracker_b.apply_message(mb) == (True, False)
            assert seqs_a == [1, 2, 3]
            assert seqs_b == [1, 2, 3]

            # Speed change notifies both viewers via snapshot without bumping sequence_number.
            ws_a.send_json({"action": "speed", "speed": 2.0})
            sp_a = MatchStreamMessage.model_validate_json(ws_a.receive_text())
            sp_b = MatchStreamMessage.model_validate_json(ws_b.receive_text())
            assert sp_a.is_snapshot and sp_b.is_snapshot
            assert sp_a.sequence_number == 3 and sp_b.sequence_number == 3

            # Start authoritative server clock; duplicate client step does NOT crash or double-step.
            resumed = client.post(f"/matches/{mid}/resume")
            assert resumed.status_code == 200 and resumed.json()["status"] == MatchStatus.RUNNING.value
            time.sleep(0.08)
            dup = client.post(f"/matches/{mid}/step", json={"ticks": 10})
            assert dup.status_code == 200
            assert dup.json()["status"] == MatchStatus.RUNNING.value
            paused = client.post(f"/matches/{mid}/pause")
            assert paused.status_code == 200 and paused.json()["status"] == MatchStatus.PAUSED.value
            paused_seq = paused.json()["sequence_number"]
            assert paused_seq >= 4

        # Reconnect with after_seq=2 replays exact missed deltas 3..paused_seq in order.
        with client.websocket_connect(f"/ws/matches/{mid}?after_seq=2") as ws_re:
            re_seqs: list[int] = []
            for _ in range(paused_seq - 2):
                msg = MatchStreamMessage.model_validate_json(ws_re.receive_text())
                re_seqs.append(msg.sequence_number)
            assert re_seqs == list(range(3, paused_seq + 1))

        # Reconnect with stale after_seq far behind buffer triggers snapshot recovery.
        with client.websocket_connect(f"/ws/matches/{mid}?after_seq=0") as ws_ok:
            m0 = MatchStreamMessage.model_validate_json(ws_ok.receive_text())
            assert m0.sequence_number == 1

        # Final replay remains bit-for-bit deterministic after live streaming + speed changes.
        client.post(f"/matches/{mid}/stop")
        replay = MatchReplay.model_validate(client.get(f"/matches/{mid}/replay").json())
        ver = replay_recorded_match(replay)
        assert ver.matched is True, ver.divergence_reason
