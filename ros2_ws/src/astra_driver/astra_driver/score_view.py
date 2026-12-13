"""Display-only driving estimates and the simulator's end-of-round score."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_RESULT = '~/.config/unity3d/DefaultCompany/UnitySim/scenario_result.json'
PENALTIES = {
    'signal': ('신호 위반', 20), 'yield': ('보행자 양보 위반', 20),
    'speeding': ('보호구역 과속', 10), 'close': ('보행자 근접', 5),
    'unnecessary_stop': ('불필요한 정지', 5), 'collision': ('충돌', 0),
}


class ScoreBoard:
    def __init__(self, result_path=DEFAULT_RESULT):
        self.path = Path(result_path).expanduser()
        self.reset()

    def reset(self):
        self.signature = self.file_signature()
        self.score = 100
        self.status = '주행 중 추정'
        self.official = False
        self.events = []
        self.offset = 0
        self.revision = 0
        self.cached = self.cache_key = None
        self.last_poll = -float('inf')
        self.previous = self.first_stamp = self.fast_since = None
        self.passed = set()
        self.zone_scored = False
        self.last_person = -float('inf')

    def file_signature(self):
        try:
            st = self.path.stat()
            return st.st_ino, st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def poll(self, now):
        if now - self.last_poll < .5:
            return
        self.last_poll = now
        sig = self.file_signature()
        if sig is None or sig == self.signature:
            return
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
            if data['reason'] == 'reset':
                self.signature = sig
                return
            score = int(data['score'])
            events = [(e['kind'], float(e['time']), float(e['s'])) for e in data['violations']]
            status = '실격' if data['disqualified'] else ('완주' if data['completed'] else '미완주')
        except (OSError, ValueError, TypeError, KeyError):
            return
        self.score, self.events = score, events
        self.signature, self.official = sig, True
        self.status = '공식 결과 · ' + status
        self.offset = 0
        self.revision += 1

    def observe(self, stamp, course, missions):
        if self.official:
            return
        if self.first_stamp is None:
            self.first_stamp = stamp
        def record(kind):
            self.events.append((kind, stamp-self.first_stamp, course.progress))
            self.score = max(0, self.score-PENALTIES[kind][1])
            self.offset = 0
            self.revision += 1

        bar, station = course.observed_bar_m, course.signal_station
        if self.previous is not None and bar is not None and station not in self.passed:
            if self.previous < bar <= course.progress and course.light in ('red', 'yellow'):
                record('signal')
                self.passed.add(station)
        self.previous = course.progress
        if missions is None:
            return
        in_zone = course.progress <= missions.school_until
        if in_zone and abs(course.speed) > 3.:
            if self.fast_since is None:
                self.fast_since = stamp
            if stamp-self.fast_since >= 1. and not self.zone_scored:
                record('speeding')
                self.zone_scored = True
        else:
            self.fast_since = None
            if not in_zone:
                self.zone_scored = False
        person = any(obj.kind == 'pedestrian' and not obj.outside_lane
                     and 0. < obj.distance <= 8. and abs(obj.lateral) <= 1.875
                     for _, _, _, obj in missions.tracks)
        if person:
            if abs(course.speed) > .5:
                if stamp-self.last_person > 1.:
                    record('yield')
                self.last_person = stamp
            elif stamp-self.last_person <= 1.:
                self.last_person = stamp

    def panel(self, height):
        key = (height, self.revision, self.offset)
        if key != self.cache_key:
            self.cached = render_panel(self, height)
            self.cache_key = key
        return self.cached


@lru_cache(maxsize=12)
def font(size, bold=False):
    name = 'Bold' if bold else 'Regular'
    return ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{name}.ttc', size)


def render_panel(board, height):
    w = 320
    im = Image.new('RGB', (w, height), '#151b23')
    d = ImageDraw.Draw(im)
    white, muted, accent = '#f0f4f8', '#acb9c8', '#7be3cc'
    def label(x, y, value, size=14, color=white, bold=False):
        d.text((x, y), value, font=font(size, bold), fill=color, anchor='lt')

    label(24, 25, '미션 점수', 23, bold=True)
    label(25, 69, board.status, 15, accent)
    digits = str(board.score)
    label(19, 102, digits, 64, bold=True)
    label(26+int(d.textlength(digits, font=font(64, True))), 144, '/ 100', 19, muted)
    d.rounded_rectangle((24, 184, 296, 189), radius=2, fill='#35414f')
    if board.score > 0:
        d.rounded_rectangle((24, 184, 24+round(272*board.score/100), 189), radius=2, fill=accent)
    label(24, 220, '감점 내역', 18, bold=True)
    label(254, 223, f'{len(board.events)}건', 15, muted)
    available = max(1, (height-346)//70)
    offset = min(board.offset, max(0, len(board.events)-available))
    visible = list(reversed(board.events))[offset:offset+available]
    if not visible:
        label(24, 272, '기록된 감점이 없습니다.', 15, muted)
    for i, (kind, sec, metres) in enumerate(visible):
        y = 261 + 70*i
        d.line((24,y,296,y),fill='#33414e')
        name, loss = PENALTIES.get(kind, (kind, 0))
        label(24,y+12,name,16,bold=True)
        amount = f'−{loss}점' if loss else ('실격' if kind == 'collision' else '기록')
        d.text((296,y+12), amount, font=font(16,True), fill='#ffac97', anchor='rt')
        label(24,y+38,f'{int(sec)//60:02d}:{int(sec)%60:02d}   ·   {metres:,.1f} m',13,muted)
    if len(board.events) > available:
        label(24,height-83,f'{offset+1}–{offset+len(visible)} / {len(board.events)}건    J 이전 기록 · K 최신',12,muted)
    d.line((24,height-58,296,height-58),fill='#33414e')
    note = 'Unity가 기록한 최종 점수' if board.official else '센서 추정 · 신호 / 양보 / 보호구역 과속'
    label(24,height-41,note,14,muted)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
