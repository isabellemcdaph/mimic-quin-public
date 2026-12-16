import math

import numpy as np
import pytest

from arm_mimic import neck_platform as n


def ring(t):
    return [(t * math.cos(math.radians(g)), t * math.sin(math.radians(g))) for g in range(0, 360, 10)]


def test_level_is_flat_horns():
    assert all(abs(v) < 1e-6 for v in n.servo_offsets().values())


def test_rods_keep_their_length():
    for p, r in ring(15) + ring(7):
        pins, off = n.plate_pins(p, r), n.servo_offsets(p, r)
        for m, th in off.items():
            a = math.radians(th)
            tip = (n.SHAFT_R + n.HORN * math.cos(a)) * n._OUT[m] + n.SIDE * n._SIDE[m] + np.array([0, 0, n.HORN * math.sin(a)])
            assert np.linalg.norm(pins[m] - tip) == pytest.approx(n.ROD)


def test_plate_is_tilted_the_right_way():
    z = {m: p[2] for m, p in n.plate_pins(10, 0).items()}
    assert z["front"] < z["left"] and z["front"] < z["right"]        # chin down
    z = {m: p[2] for m, p in n.plate_pins(0, 10).items()}
    assert z["left"] < z["right"]                                    # tilt left
    pins = n.plate_pins(6, 8)
    k = np.cross(pins["left"] - pins["front"], pins["right"] - pins["front"])
    assert math.degrees(math.acos(abs(k[2]) / np.linalg.norm(k))) == pytest.approx(10)


def test_safe_range_stays_inside_the_servo_limits():
    assert math.hypot(*n.plate_pose(40, 40)[:2]) == pytest.approx(n.MAX_TILT)
    for p, r in ring(18):   # the most config.yaml allows; its servo limits are 32-148
        assert all(abs(v) <= 58 for v in n.servo_offsets(p, r).values())


def test_up_lifts_all_three_the_same():
    v = list(n.servo_offsets(up=8).values())
    assert v[0] > 0 and v[1] == pytest.approx(v[0]) and v[2] == pytest.approx(v[0])


def test_out_of_reach_raises():
    with pytest.raises(ValueError):
        n.servo_offsets(30, 0)
