import asyncio

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from ..schemas.training import BackwardRequest, BackwardTraceSummary, CellRequest, ControlRequest, SessionRequest, StepRequest
from ..tracer.backward_tracer import adamw_cell, run_backward
from ..training.corpus import CORPORA
from ..training.session import TrainingSession
from .runtime import Runtime, runtime


router = APIRouter()


def sessions(state):
    return state.extension('wave1c.sessions', dict)


@router.post('/traces/backward', response_model=BackwardTraceSummary)
def backward(body: BackwardRequest, state: Runtime = Depends(runtime)):
    return run_backward(state, body)


@router.post('/traces/backward/{backward_id}/adamw-cell')
def cell(backward_id: str, body: CellRequest, state: Runtime = Depends(runtime)):
    return adamw_cell(state.get_vault(backward_id), body)


@router.get('/training/corpora')
def corpora():
    return [dict(corpus_id=key, name=name, text=text) for key, (name, text) in CORPORA.items()]


@router.post('/training/sessions')
def create(body: SessionRequest, state: Runtime = Depends(runtime)):
    session = TrainingSession(state, body)
    sessions(state)[session.session_id] = session
    return session.summary()


@router.get('/training/sessions/{session_id}')
def read(session_id: str, state: Runtime = Depends(runtime)):
    return sessions(state)[session_id].summary()


@router.post('/training/sessions/{session_id}/step')
def step(session_id: str, body: StepRequest = StepRequest(), state: Runtime = Depends(runtime)):
    return sessions(state)[session_id].manual(body.n)


@router.post('/training/sessions/{session_id}/control')
def control(session_id: str, body: ControlRequest, state: Runtime = Depends(runtime)):
    return sessions(state)[session_id].control(body.action)


@router.get('/training/sessions/{session_id}/snapshots')
def snapshots(session_id: str, state: Runtime = Depends(runtime)):
    return sessions(state)[session_id].summary()['snapshots']


@router.get('/training/sessions/{session_id}/snapshots/{snapshot_step}')
def snapshot(session_id: str, snapshot_step: int, state: Runtime = Depends(runtime)):
    return sessions(state)[session_id].snapshot_at(snapshot_step)


@router.websocket('/ws/train/{session_id}')
async def stream(socket: WebSocket, session_id: str):
    session = sessions(socket.app.state.runtime).get(session_id)
    if session is None:
        await socket.close(code=1008)
        return
    await socket.accept()
    cursor = 0

    def pending():
        with session.lock:
            return session.history[cursor:], session.status

    try:
        while True:
            rows, status = await run_in_threadpool(pending)
            for row in rows:
                await socket.send_json(row)
            cursor += len(rows)
            if status in {'completed', 'stopped', 'failed'}:
                await socket.close()
                return
            try:
                message = await asyncio.wait_for(socket.receive(), timeout=0.05)
                if message['type'] == 'websocket.disconnect':
                    return
            except TimeoutError:
                pass
    except WebSocketDisconnect:
        return
