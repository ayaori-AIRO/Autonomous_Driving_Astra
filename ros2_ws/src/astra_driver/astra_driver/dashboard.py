"""Read-only live dashboard. Distances are measured forward from base_link."""
from functools import lru_cache
from math import degrees

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .course import TURNS

BG, CARD, LINE = '#121c28', '#1b2a39', '#304153'
WHITE, MUTED, MINT, GOLD = '#eff6fc', '#a7bacc', '#50e1c4', '#ffc266'
COURSE_LENGTH = 2891.  # Published nominal length, display only.
MISSIONS = {'clear': '일반 주행', 'school': '어린이보호구역', 'yield': '보행자 양보',
            'vehicle/cone': '차량·고깔콘 대응', 'roadside obstacle': '도로변 장애물'}
LAMPS = {'red': ('빨강', '#ff7777'), 'yellow': ('노랑', GOLD), 'green': ('초록', MINT)}


@lru_cache(maxsize=24)
def font(size, bold):
    weight = 'Bold' if bold else 'Regular'
    return ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc',
                              size, index=1, layout_engine=0)


@lru_cache(maxsize=256)
def glyphs(text, size, bold):
    # Reuse labels across frames without caching whole camera images.
    face = font(size, bold)
    left, top, right, bottom = face.getbbox(text)
    mask = Image.new('L', (right-left, bottom-top))
    ImageDraw.Draw(mask).text((-left, -top), text, font=face, fill=255)
    return mask


def label(image, x, y, text, size=15, colour=WHITE, bold=False, right=False):
    mask = glyphs(text, size, bold)
    x -= mask.width if right else 0
    y -= mask.height//2
    image.paste(colour, (x, y, x+mask.width, y+mask.height), mask)


def navigation(course):
    if course.done:
        return '도착 완료', ''
    if course.turn_index < len(TURNS):
        at, direction = TURNS[course.turn_index]
        turn = '우회전' if direction == 'right' else '좌회전'
        return turn, '회전 중' if course.turn_active else f'{max(0., at-course.progress):.1f} m'
    room = course.finish_room
    return '도착 지점', '정지선 탐색' if room is None else f'{max(0., room):.1f} m'


def nearest_obstacles(missions):
    nearest = [None, None]
    if missions is not None:
        for _, _, _, obj in missions.tracks:
            i = int(obj.vehicle_or_cone)
            if nearest[i] is None or obj.distance < nearest[i].distance:
                nearest[i] = obj
    return nearest


def dashboard(height, course, missions, command, steer):
    image = Image.new('RGB', (360, 846), BG)
    draw = ImageDraw.Draw(image)

    def row(y, key, value, colour=WHITE, size=16):
        label(image, 22, y, key, 15, MUTED)
        label(image, 338, y, value, size, colour, True, right=True)

    for y in (57, 238, 421, 555):
        draw.line((22, y, 338, y), LINE)
    label(image, 22, 28, 'ASTRA', 24, MINT, True)
    state = '자율주행'
    if not command:
        state = '정차' if abs(course.speed) < .15 else '감속 중'
    if course.done:
        state = '도착 완료'
    label(image, 338, 28, state, 15, MINT if command else GOLD, True, True)
    label(image, 22, 84, '현재 속도', 15, MUTED)
    speed = f'{course.speed*3.6:.1f}'
    label(image, 20, 130, speed, 56, WHITE, True)
    label(image, 28+glyphs(speed, 56, True).width, 145, 'km/h', 14, MUTED)
    for y, key, value, colour in ((102, '실제', course.speed, WHITE), (134, '명령', command, MINT)):
        label(image, 226, y, key, 14, MUTED)
        label(image, 338, y, f'{value:.1f} m/s', 15, colour, True, True)
    side = '좌측' if steer > 0 else '우측'
    row(188, '조향 명령', f'{side} {abs(degrees(steer)):.2f}°' if abs(degrees(steer)) >= .005 else '직진')
    draw.line((22, 214, 338, 214), LINE, 2)
    for x in range(36, 337, 16):
        draw.line((x, 208, x, 220), MUTED if x == 180 else LINE)
    x = 180-round(156*np.clip(steer/.58, -1, 1))
    draw.rounded_rectangle((x-2, 205, x+2, 223), 2, MINT)
    row(268, '주행 시간', course.elapsed_text, WHITE, 22)
    fraction = 1. if course.done else min(.999, course.progress/COURSE_LENGTH)
    row(305, f'{course.progress:,.1f} / {COURSE_LENGTH:,.0f} m', f'{fraction:.1%}', MINT, 18)
    draw.rounded_rectangle((22, 326, 338, 332), 3, LINE)
    if fraction > 0:
        draw.rounded_rectangle((22, 326, 22+round(316*fraction), 332), 3, MINT)
    turn, distance = navigation(course)
    draw.rounded_rectangle((22, 350, 338, 405), 9, '#153633')
    label(image, 38, 377, turn, 20, MINT, True)
    if distance:
        label(image, 322, 377, distance, 21, MINT, True, True)
    lamp, colour = LAMPS.get(course.light, ('미검출', MUTED))
    label(image, 22, 450, '신호등', 15, MUTED)
    label(image, 261, 450, lamp, 15, colour, True, True)
    for x, (name, (_, tint)) in zip((283, 306, 329), LAMPS.items()):
        draw.ellipse((x-7, 443, x+7, 457), tint if course.light == name else LINE)
    reason = missions.reason if missions else None
    row(489, '현재 미션', MISSIONS.get(reason, '비활성'), GOLD if reason and reason != 'clear' else WHITE)
    row(528, '노면 역광', ('감지됨' if course.fusion.glare else '미검출') if missions else '비활성',
        GOLD if course.fusion.glare else MUTED)
    label(image, 22, 587, '장애물 감지', 20, WHITE, True)
    label(image, 338, 587, '가장 가까운 대상', 13, MUTED, right=True)
    for y, name, obj in zip((641, 705), ('보행자', '차량·고깔콘'), nearest_obstacles(missions)):
        draw.rounded_rectangle((22, y-27, 338, y+27), 9, CARD)
        label(image, 38, y, name, 16, WHITE, True)
        if obj is None:
            label(image, 322, y, '미검출' if missions else '비활성', 15, MUTED, right=True)
        else:
            if obj.outside_lane:
                label(image, 151, y, '차로 밖', 13, MUTED)
            label(image, 322, y, f'{obj.distance:.1f} m', 20, GOLD, True, True)
    if course.done:
        action = '도착 정차'
    elif course.wait:
        action = '신호 대기' if not command else '신호 접근'
    elif not command:
        action = '정지 명령'
        if missions and missions.speed_limit == 0:
            action = MISSIONS[reason] + ' · 정지'
    elif missions and command >= missions.speed_limit - .001:
        action = MISSIONS[reason] + ' · 속도 제한'
    else:
        action = '회전 중' if course.turn_active else '주행 중'
    row(773, '현재 판단', action, GOLD if not command else MINT)
    label(image, 22, 814, '차량 기준 전방 거리' if missions else '시나리오 모드에서 감지합니다', 14, MUTED)
    panel = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    return panel if height == 846 else cv2.resize(panel, (360, height), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=12)
def header(width, title, caption, accent=False):
    image = Image.new('RGB', (width, 30), BG)
    label(image, 12, 15, title, 15, MINT if accent else WHITE, True)
    label(image, width-12, 15, caption, 12, MUTED, True, True)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
