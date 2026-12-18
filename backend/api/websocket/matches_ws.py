"""WebSocket endpoint streaming ordered match updates with reconnect snapshot support (§17.1)."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.services.match_manager import MatchSessionManager

router = APIRouter()


@router.websocket("/ws/matches/{match_id}")
async def match_state_websocket(
    websocket: WebSocket,
    match_id: str,
    after_seq: int = -1,
) -> None:
    """Stream MatchStreamMessage payloads and support explicit snapshot / control requests."""
    manager: MatchSessionManager = websocket.app.state.matches
    try:
        manager.get_match_state(match_id)
    except KeyError:
        await websocket.close(code=4404)
        return

    await websocket.accept()
    last_sent_seq = after_seq
    try:
        initial_msgs = (
            (manager.get_snapshot(match_id),)
            if after_seq < 0
            else manager.get_messages_after(match_id, after_seq)
        )
        for msg in initial_msgs:
            await websocket.send_text(msg.model_dump_json())
            last_sent_seq = max(last_sent_seq, msg.sequence_number)

        while True:
            payload = await websocket.receive_json()
            action = str(payload.get("action", "poll"))
            if action == "snapshot":
                snap = manager.get_snapshot(match_id)
                await websocket.send_text(snap.model_dump_json())
                last_sent_seq = max(last_sent_seq, snap.sequence_number)
                continue
            if action == "step":
                ticks = max(1, min(60, int(payload.get("ticks", 1))))
                manager.step_match(match_id, ticks=ticks)
            elif action == "pause":
                manager.pause_match(match_id)
            elif action == "resume":
                manager.resume_match(match_id)
            elif action == "stop":
                manager.stop_match(match_id)

            client_seq = int(payload.get("after_seq", last_sent_seq))
            updates = manager.get_messages_after(match_id, client_seq)
            for msg in updates:
                await websocket.send_text(msg.model_dump_json())
                last_sent_seq = max(last_sent_seq, msg.sequence_number)
    except WebSocketDisconnect:
        return
