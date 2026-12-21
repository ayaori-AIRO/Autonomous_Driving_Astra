from astra_driver.controller import CourseController
from astra_driver.course import TURNS
from astra_driver.dashboard import dashboard, navigation, nearest_obstacles
from astra_driver.missions import MissionControl, Obstacle


def test_live_distances_reset_even_when_stop_command_is_held():
    missions = MissionControl()
    pedestrian = Obstacle(8., 0., .5, False)
    vehicle = Obstacle(15., 3., 2., True, outside_lane=True)
    missions.limit([Obstacle(12., 1., .5, False), vehicle, pedestrian], 0., 0., 0., 1.)
    assert nearest_obstacles(missions) == [pedestrian, vehicle]
    assert dashboard(846, CourseController(True), missions, 0., -.05).shape == (846, 360, 3)
    missions.limit([], 0., 0., 0., 1.1)
    assert nearest_obstacles(missions) == [None, None]
    assert missions.reason == 'yield'


def test_dashboard_without_scenario_and_finish():
    course = CourseController()
    course.progress = 27.6
    assert navigation(course) == ('우회전', '271.9 m')
    assert dashboard(846, course, None, 3., 0.).shape == (846, 360, 3)
    course.turn_active = True
    assert navigation(course)[1] == '회전 중'
    course.turn_index = len(TURNS)
    course.turn_active = False
    assert navigation(course)[1] == '정지선 탐색'
    course.done = True
    assert navigation(course)[0] == '도착 완료'
