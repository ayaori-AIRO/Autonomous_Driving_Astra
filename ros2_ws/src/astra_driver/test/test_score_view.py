import json
from types import SimpleNamespace

from astra_driver.score_view import ScoreBoard


def test_live_deductions_then_official_result(tmp_path):
    path = tmp_path/'result.json'
    result = dict(score=90, completed=True, disqualified=False, reason='completed',
                  violations=[dict(kind='speeding', time=60., s=200.)])
    path.write_text(json.dumps(result))
    board = ScoreBoard(path)
    c = SimpleNamespace(speed=4., progress=49., observed_bar_m=50., signal_station=50., light='red')
    m = SimpleNamespace(school_until=100., tracks=[])
    board.observe(1., c, m)
    c.progress = 51.
    board.observe(2.1, c, m)
    board.observe(3., c, m)
    board.poll(3.)
    assert board.score == 70 and not board.official
    path.write_text('{')
    board.poll(4.)
    assert board.score == 70
    path.write_text(json.dumps(result))
    board.poll(5.)
    assert board.score == 90 and board.official and len(board.events) == 1
    board.reset()
    board.poll(6.)
    assert board.score == 100 and not board.official
