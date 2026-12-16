import math
import pytest
from arm_mimic import neck_ik as n


def test_level_is_zero():
    assert all(abs(v) < 1e-9 for v in n.servo_offsets(0, 0, 0).values())


def test_pure_yaw_turns_all_three_the_same():
    o = n.servo_offsets(0, 0, 15)
    assert o["front"] == pytest.approx(o["left"]) == pytest.approx(o["right"]) == pytest.approx(-15)


def test_roll_leaves_the_front_motor_alone():
    o = n.servo_offsets(0, 20, 0)
    assert abs(o["front"]) < 1e-6 and o["left"] < 0 < o["right"]


def test_pins_stay_on_their_bars():
    """Forward check: with the computed inputs, every bar4 still spans ALPHA2."""
    for pose in [(10, 0, 0), (-15, 10, 5), (20, -20, -10)]:
        R = n._rot(*pose)
        o = n.servo_offsets(*pose)
        for m, az in n.PIN_AZIMUTH.items():
            phi = math.radians(n._HOME[m] + o[m])
            w = (math.sin(n.ALPHA1) * math.cos(phi), -math.cos(n.ALPHA1), math.sin(n.ALPHA1) * math.sin(phi))
            v = n.pin_vector(az, R)
            assert sum(a * b for a, b in zip(w, v)) == pytest.approx(math.cos(n.ALPHA2), abs=1e-9)


def test_unreachable_raises():
    with pytest.raises(ValueError):
        n.servo_offsets(80, 0, 0)


def test_matches_published_matlab_port():
    import itertools
    for pose in itertools.product(range(-30, 31, 10), range(-30, 31, 10), range(-40, 41, 20)):
        a, b = n.servo_offsets(*pose), n.servo_offsets_published(*pose)
        for m in a:
            assert a[m] == pytest.approx(b[m], abs=1e-6)


def test_pins_match_the_printed_plate():
    """Hole spacing measured in CAD: 110.78 / 125.50 / 123.72 deg."""
    f, l, r = (n.PIN_AZIMUTH[m] for m in ("front", "left", "right"))
    assert (l - f, r - l, 360 + f - r) == pytest.approx((110.78, 125.50, 123.72))


def test_total_tilt_stays_in_the_safe_range():
    p, r, y = n.plate_pose(40, 40, 90)
    assert math.hypot(p, r) == pytest.approx(n.MAX_TILT) and p == pytest.approx(r) and y == n.MAX_YAW
    assert n.plate_pose(2, -3, 5) == pytest.approx((2 * n.GAIN, -3 * n.GAIN, 5 * n.YAW_GAIN))
