"""Slow contact approach, collision safety net and stepped release for OT2 placements."""

from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from AFL.automation.manipulate.ufactory_xarm import stations as stations_module
from AFL.automation.manipulate.ufactory_xarm import ufactory as ufactory_module
from AFL.automation.manipulate.ufactory_xarm.ufactory import xArmManipulator

from .test_ot2_deck_clearance import deck, motion_arm, pickup  # noqa: F401  (fixtures)

GRASP_MM = 25.  # pickup() grasps at 25 mm; the default workcell adds 8 mm clearance.


@pytest.fixture
def arm(motion_arm, monkeypatch):
    """Record each move's speed override and every collision-sensitivity window."""
    events = []

    def move(target, *args, speed_mm_s=None, **kwargs):
        motion_arm.test_moves.append(tuple(target))
        events.append(("move", tuple(target[:3]), speed_mm_s))
        motion_arm._last_tcp_pose = tuple(target)

    @contextmanager
    def sensitivity(value):
        events.append(("sensitivity", value))
        yield
        events.append(("restore", value))

    monkeypatch.setattr(motion_arm, "_move_pose", move)
    monkeypatch.setattr(motion_arm, "_temporary_collision_sensitivity", sensitivity)
    sleeps = []
    monkeypatch.setattr(ufactory_module.time, "sleep", sleeps.append)
    monkeypatch.setattr(stations_module.time, "sleep", sleeps.append)
    motion_arm.test_events = events
    motion_arm.test_sleeps = sleeps
    pickup(motion_arm, location="1A1", retreat=True)
    events.clear()
    motion_arm.command_log.clear()
    return motion_arm


def gripper_gaps(arm):
    return [entry["gap_mm"] for entry in arm.command_log if entry["command"] == "set_gripper"]


def test_contact_placement_descends_slowly_under_the_safety_net_then_releases_in_steps(arm):
    result = arm.station_operation(
        "OT2", "place", location="3A1", hold_time_s=3, release=True,
        contact_approach_mm=5, contact_speed_mm_s=2, contact_collision_sensitivity=4,
        release_steps=3, release_step_dwell_s=.5,
    )
    assert result["success"], result

    target = arm.test_moves[-1][:3]
    pre_contact, final_move = arm.test_events[-4], arm.test_events[-2]
    # Normal speed to 5 mm above the target, then 2 mm/s inside the sensitivity window.
    assert pre_contact[0] == "move" and pre_contact[2] is None
    assert pre_contact[1] == pytest.approx((target[0], target[1], target[2] + .005))
    assert arm.test_events[-3:] == [("sensitivity", 4), final_move, ("restore", 4)]
    assert final_move[1:] == (pytest.approx(target), 2.)
    assert sum(1 for event in arm.test_events if event[0] == "sensitivity") == 1

    # Hold, then open 25 -> 33 mm in three equal steps with dwells only between steps.
    assert arm.test_sleeps == [3., .5, .5]
    assert gripper_gaps(arm) == pytest.approx([25 + 8 / 3, 25 + 16 / 3, 33.])
    assert "contact approach at OT2 at 2 mm/s" in result["completed_steps"]
    assert "release gripper step 3/3 (gap 33.00 mm)" in result["completed_steps"]
    assert arm.attached_labware is None


def test_contact_approach_without_speed_or_sensitivity_only_adds_the_waypoint(arm):
    result = arm.station_operation("OT2", "place", location="3A1", release=True,
                                   contact_approach_mm=5)
    assert result["success"], result
    assert [event for event in arm.test_events if event[0] != "move"] == []
    assert all(event[2] is None for event in arm.test_events)
    assert arm.test_moves[-2][2] == pytest.approx(arm.test_moves[-1][2] + .005)


def test_contact_waypoint_is_skipped_when_already_below_it(arm):
    result = arm.station_operation("OT2", "place", location="3A1", release=True,
                                   contact_approach_mm=500, contact_speed_mm_s=3)
    assert result["success"], result
    # The whole final leg is slow; the arm never climbs to reach the waypoint.
    assert arm.test_events[-1][2] == 3.
    assert all(event[2] is None for event in arm.test_events[:-1])
    assert max(move[2] for move in arm.test_moves) < .5


def test_defaults_keep_the_original_placement(arm):
    result = arm.station_operation("OT2", "place", location="3A1", release=True)
    assert result["success"], result
    assert all(event[0] == "move" and event[2] is None for event in arm.test_events)
    assert gripper_gaps(arm) == [pytest.approx(33.)]
    assert "release gripper" in result["completed_steps"]
    assert arm.test_sleeps == []


def test_deferred_release_uses_the_saved_profile_or_explicit_overrides(arm):
    result = arm.station_operation("OT2", "place", location="3A1", release_steps=4)
    assert result["success"], result
    assert arm.release(release_steps=2, release_step_dwell_s=1)["success"]
    assert gripper_gaps(arm) == pytest.approx([29., 33.])
    assert arm.test_sleeps == [1.]


def test_deferred_release_defaults_to_the_saved_profile(arm):
    assert arm.station_operation("OT2", "place", location="3A1", release_steps=4)["success"]
    assert arm.release()["success"]
    assert gripper_gaps(arm) == pytest.approx([27., 29., 31., 33.])


@pytest.mark.parametrize("options, message", [
    ({"contact_speed_mm_s": 2}, "require contact_approach_mm"),
    ({"contact_collision_sensitivity": 4}, "require contact_approach_mm"),
    ({"contact_approach_mm": 0}, "contact_approach_mm must be a finite positive number"),
    ({"contact_approach_mm": 5, "contact_speed_mm_s": -1}, "contact_speed_mm_s must be"),
    ({"contact_approach_mm": 5, "contact_collision_sensitivity": 6}, "integer from 0 to 5"),
    ({"contact_approach_mm": 5, "contact_collision_sensitivity": True}, "integer from 0 to 5"),
    ({"release_steps": 0}, "release_steps must be a positive integer"),
    ({"release_steps": 2.5}, "release_steps must be a positive integer"),
    ({"release_step_dwell_s": -1}, "release_step_dwell_s must be finite"),
])
def test_invalid_options_fail_before_any_motion(arm, options, message):
    arm.test_entries.clear()
    result = arm.station_operation("OT2", "place", location="3A1", release=True, **options)
    assert result["success"] is False
    assert message in result["message"]
    assert arm.test_entries == [] and arm.test_events == []
    assert arm.attached_labware is not None


def test_bio_gripper_rejects_stepped_release():
    bio = xArmManipulator(simulation=True, gripper_type="bio")
    with pytest.raises(ValueError, match="BIO gripper cannot release in steps"):
        bio._validate_release_profile(2, 0)
    assert bio._validate_release_profile(1, 0) == (1, 0.)


def test_move_pose_speed_override_applies_to_one_line_only():
    arm = xArmManipulator(simulation=True, arm_speed_mm_s=100)
    arm._arm = Mock()
    arm._arm.set_position.return_value = 0
    arm._arm.get_position.return_value = (0, [0, 0, 0, 0, 0, 0])
    arm._move_pose((0, 0, 0, 0, 0, 0), "OT2", speed_mm_s=2)
    arm._move_pose((0, 0, 0, 0, 0, 0), "OT2")
    speeds = [call.kwargs["speed"] for call in arm._arm.set_position.call_args_list]
    assert speeds == [2, 100]
    assert arm.arm_speed_mm_s == 100


class StickySpeedSDK:
    """Mimic SDK 1.18 set_position: an omitted speed reuses the last one given."""

    def __init__(self, speed=100.):
        self.last_used_tcp_speed = speed
        self.speeds = []

    def set_position(self, *pose, speed=None, **kwargs):
        if speed is not None:
            self.last_used_tcp_speed = speed
        self.speeds.append(self.last_used_tcp_speed)
        return 0

    def get_position(self):
        return 0, [0, 0, 0, 0, 0, 0]


def test_unconfigured_speed_returns_to_the_sdk_speed_after_an_override():
    arm = xArmManipulator(simulation=True)
    assert arm.arm_speed_mm_s is None
    arm._arm = StickySpeedSDK(speed=150.)
    pose = (0, 0, 0, 0, 0, 0)
    arm._move_pose(pose, "OT2")
    arm._move_pose(pose, "OT2", speed_mm_s=5)
    arm._move_pose(pose, "OT2")  # e.g. the retreat after release
    arm._move_pose(pose, "OT2", speed_mm_s=5)
    arm._move_pose(pose, "OT2")
    assert arm._arm.speeds == [150., 5, 150., 5, 150.]
