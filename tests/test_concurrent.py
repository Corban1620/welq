from types import SimpleNamespace
import queue
import torch

from welq.server import EOS_IDS, _BatchJob, _ContinuousBatcher
from welq.engine.qwen4_batch import Qwen4Batch


class _FakeBatch:
    def __init__(self):
        self.calls = []

    def move_slot(self, dst, src):
        self.calls.append(('move', dst, src))

    def copy_slot_to_engine(self, slot):
        self.calls.append(('load', slot))


def _job(jid=1, max_tokens=8, cancel_event=None):
    return _BatchJob(jid, [1, 2, 3], max_tokens, 0.0, 1.0, 0, None, cancel_event, None)


def test_qwen4_batch_class_and_slot_constants():
    assert Qwen4Batch is not None
    assert 248044 in EOS_IDS


def test_batch_job_emit_meta_and_done():
    j = _job(jid=7, max_tokens=2)
    b = _ContinuousBatcher.__new__(_ContinuousBatcher)
    b._emit(j, 11)
    assert not j.done and j.tokens_emitted == 1 and j.pending_token is None
    tok, meta = j.out_q.get(timeout=0.1)
    assert tok == 11 and meta['first'] is True and meta['cached_tokens'] == 0
    b._emit(j, 12)
    assert j.done and j.tokens_emitted == 2 and j.last_token == 12
    tok, meta = j.out_q.get(timeout=0.1)
    assert tok == 12 and meta['first'] is False
    assert j.out_q.get(timeout=0.1) is None


def test_batch_job_eos_finishes_and_cancel_sentinel():
    j = _job(max_tokens=99)
    b = _ContinuousBatcher.__new__(_ContinuousBatcher)
    b._emit(j, next(iter(EOS_IDS)))
    assert j.done
    assert j.out_q.get(timeout=0.1)[0] in EOS_IDS
    assert j.out_q.get(timeout=0.1) is None
    j2 = _job(max_tokens=99)
    j2.done = True
    j2.out_q.put(None)


def test_continuous_batcher_reap_compacts_and_resumes_single():
    b = _ContinuousBatcher.__new__(_ContinuousBatcher)
    b.batch = _FakeBatch()
    b.single_mode = False
    b.eng = SimpleNamespace(reset_state=lambda: None)
    j0, j1, j2 = _job(1), _job(2), _job(3)
    j0.slot, j1.slot, j2.slot = 0, 1, 2
    b.active = [j0, j1, j2]
    j1.cancel_event.set()
    assert b._reap() is True
    assert b.active == [j0, j2]
    assert j2.slot == 1 and j0.slot == 0
    assert b.batch.calls == [('move', 1, 2)]
    assert j1.out_q.get(timeout=0.1) is None
    j0.done = True
    assert b._reap() is True
    assert b.active == [j2]
    assert b.single_mode is True and j2.slot is None
    assert b.batch.calls[-2:] == [('move', 0, 1), ('load', 0)]


def test_continuous_batcher_mtp_to_backbone_materializes_bonus_once():
    b = _ContinuousBatcher.__new__(_ContinuousBatcher)
    b.server = SimpleNamespace(session=SimpleNamespace(pending=77))
    j = _job(max_tokens=8)
    j.mtp_active = True
    j.mtp_steps = 1
    j.tokens_emitted = 2
    j.first_meta = False
    j.pending_token = 55
    b._convert_mtp_to_backbone(j)
    assert j.mtp_active is False and j.pending_token == 77
    assert j.tokens_emitted == 3
    tok, meta = j.out_q.get(timeout=0.1)
    assert tok == 77 and meta['first'] is False
    # calling again is a no-op (no duplicate bonus)
    b._convert_mtp_to_backbone(j)
    assert j.out_q.empty()


def test_continuous_batcher_cancel_cleanup_queues_sentinel():
    b = _ContinuousBatcher.__new__(_ContinuousBatcher)
    b.batch = _FakeBatch()
    b.single_mode = False
    b.active = []
    j = _job(max_tokens=8)
    j.slot = 0
    j.cancel_event.set()
    b.active = [j]
    b._reap()
    assert b.active == []
    assert not b.single_mode
    assert j.out_q.get(timeout=0.1) is None


def test_qwen4_batch_import_has_expected_api():
    for name in ('copy_engine_to_slot', 'copy_slot_to_engine', 'move_slot',
                 'capture_graph', 'capture_graphs', 'step', 'pre_step'):
        assert callable(getattr(Qwen4Batch, name))
