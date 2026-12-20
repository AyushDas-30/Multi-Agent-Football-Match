"""WebSocket endpoint pushing ordered live match updates to multiple viewers (Backlog item 3)."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.services.match_manager import (
    DEFAULT_SUBSCRIBER_QUEUE_MAXSIZE,
    MatchSessionManager,
)

router = APIRouter()


@router.websocket("/ws/matches/{match_id}")
async def match_state_websocket(
    websocket: WebSocket,
    match_id: str,
    after_seq: int = -1,
) -> None:
    """Subscribe a viewer to ordered server-pushed updates with bounded queues & snapshot recovery."""
    manager: MatchSessionManager = websocket.app.state.matches
    try:
        manager.get_match_state(match_id)
    except KeyError:
        await websocket.close(code=4404)
        return

    await websocket.accept()
    loop = asyncio.get_running_loop()
    queue_maxsize = max(
        1,
        int(getattr(websocket.app.state, "ws_queue_maxsize", DEFAULT_SUBSCRIBER_QUEUE_MAXSIZE)),
    )
    out_queue: asyncio.Queue = asyncio.Queue(maxsize=queue_maxsize)
    subscription = (loop, out_queue)
    manager.subscribe(match_id, subscription)
    send_lock = asyncio.Lock()
    last_sent_seq = after_seq

    async def _send_once(msg) -> None:
        nonlocal last_sent_seq
        async with send_lock:
            if not msg.is_snapshot and msg.sequence_number <= last_sent_seq:
                return
            await websocket.send_text(msg.model_dump_json())
            last_sent_seq = max(last_sent_seq, msg.sequence_number)

    async def _send_loop() -> None:
        while True:
            msg = await out_queue.get()
            if msg is None:
                try:
                    await _send_once(manager.get_snapshot(match_id))
                except KeyError:
                    return
                continue
            await _send_once(msg)

    sender_task = asyncio.create_task(_send_loop())
    try:
        initial_msgs = (
            (manager.get_snapshot(match_id),)
            if after_seq < 0
            else manager.get_messages_after(match_id, after_seq)
        )
        for msg in initial_msgs:
            await _send_once(msg)

        while True:
            payload = await websocket.receive_json()
            action = str(payload.get("action", "poll"))
            if action == "snapshot":
                await _send_once(manager.get_snapshot(match_id))
                continue
            if action == "step":
                ticks = max(1, min(60, int(payload.get("ticks", 1))))
                manager.step_match(match_id, ticks=ticks, client_initiated=True)
            elif action == "pause":
                manager.pause_match(match_id)
                continue
            elif action == "resume":
                manager.resume_match(match_id)
                continue
            elif action == "stop":
                manager.stop_match(match_id)
                continue
            elif action == "speed":
                manager.set_speed(match_id, float(payload["speed"]))
                continue

            client_seq = int(payload.get("after_seq", last_sent_seq))
            for msg in manager.get_messages_after(match_id, client_seq):
                await _send_once(msg)
    except WebSocketDisconnect:
        return
    finally:
        sender_task.cancel()
        manager.unsubscribe(match_id, subscription)
