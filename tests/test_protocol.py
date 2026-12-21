import os
from pathlib import Path
import sys
import pytest
from vtg_protocol import parsers, scoring, protocols, timing_check as clock
from vtg_protocol.data import Dataset


def test_formats():
    assert parsers.strict("<answer>2.0 to 4</answer>") == (2, 4)
    assert parsers.strict("00:10 - 01:05") is None
    assert parsers.lenient("00:10 - 01:05") == (10, 65)
    assert parsers.extended("start=1.2 end=3.4") == (1.2, 3.4)
    assert parsers.extended("<think>start=1 end=2") is None
    assert parsers.strict("<time>[3,5]</time>", "time_tag") == (3, 5)
    assert parsers.external("timezero", "<answer>2 to 4</answer>") is not None


def test_metrics():
    assert scoring.iou((3, 1), (2, 4)) == pytest.approx(1/3)
    assert scoring.iou(None, (1, 4)) == 0
    assert scoring.iou((0, 0), (0, 0)) == 0
    assert scoring.recall_at_k([[(4, 5), (1, 2)]], [(1, 2)], 2) == 100


def test_resampling():
    def data(bits):
        return [dict(qid=i, video=i//2, iou={"extended": v}) for i, v in enumerate(bits)]
    x, y = data([1, 1, 0, 0]), data([0, 0, 1, 0])
    value = scoring.paired_bootstrap(x, y)
    assert value == (25, -50, 100) == scoring.paired_bootstrap(x, y)
    with pytest.raises(ValueError):
        scoring.paired_bootstrap(x, y[::-1])


def test_clock():
    def trials(rate):
        return [dict(qid=i, dur=20 << (i//12), gs=4, ge=8, raw=f"{4*rate} to {8*rate}") for i in range(48)]
    a, b = trials(1), trials(.5)
    assert clock.r(b) == .5 and clock.rho(a, b) == 2
    band = clock.tolerance_band([a, a])
    assert band == (1, 1)
    assert clock.decision(a, a, band) == "compatible"
    assert clock.decision(b, a, band) == "incompatible"


def test_protocols():
    assert "jump" in protocols.prompt("jump", "W18")
    assert not protocols.WORDINGS["W6"]["written_after_analysis"]
    assert protocols.WORDINGS["W7"]["written_after_analysis"]
    assert len(protocols.ADAPTERS) == 11
    assert "64" in protocols.adapter("TVG-R1")[1]


def test_equivalence():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce/score"))
    import record
    for raw in ("1 to 2", "start=0 end=4", "no event", "1 to 80"):
        check(record, dict(qid=0, video="v", dur=10, gs=1, ge=3, raw=raw), "a_to_b")


def check(record, row, fmt):
    expected = record.score(row, fmt)["iou"]
    for parser, value in expected.items():
        assert scoring.score(row, parser, fmt) == value
        if "iou" in row:
            assert row["iou"][parser] == value


@pytest.mark.skipif("VTG_SNAPSHOT" not in os.environ, reason="Set VTG_SNAPSHOT for the released-cell test")
def test_released_cells():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce/score"))
    import record
    data = Dataset(os.environ["VTG_SNAPSHOT"])
    for model in ("tr1", "qwen25", "tl", "mimo"):
        keys = dict(benchmark="Charades-STA", model_id=model, run="controlled",
                    template="timer1_default", input_order="video_first", library="vllm011")
        for row in data.load(**keys)[::10]:
            check(record, row, "a_to_b")
