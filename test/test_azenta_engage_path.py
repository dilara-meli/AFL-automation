from contextlib import nullcontext
import json
import math

import pytest
import yaml

from AFL.automation.manipulate.ufactory_xarm.labware import Vial
from AFL.automation.manipulate.ufactory_xarm.stations import (
    AzentaIntelliXCapS1, CONFIG_DIRECTORY,
)
from AFL.automation.manipulate.ufactory_xarm.ufactory import xArmManipulator


class MotionSDK:
    """Record commanded TCP segments and provide controller pose feedback."""

    connected = True

    def __init__(self):
        self.position = [500., 50., 300., 180., 0., 0.]
        self.joints = [0.] * 7
        self.segments = []
        self.commands = []
        self.fail_move = None
        self.mode = 0
        self.modes = []
        self.detection_params = []
        self.state = 2
        # Report-cached controller error.
        self.error_code = 0

    def set_mode(self, mode, detection_param=None):
        self.mode = mode
        self.modes.append(mode)
        if detection_param is not None:
            self.detection_params.append(detection_param)
        return 0

    def set_state(self, state):
        return 0

    def get_err_warn_code(self):
        return 0, [self.error_code, 0]

    def clean_error(self):
        self.commands.append("clean_error")
        self.error_code = 0
        return 0

    def clean_warn(self):
        return 0

    def set_servo_angle(self, *, angle, **options):
        self.commands.append("joints")
        self.joints = list(angle)
        self.position = [500., 50., 300., 180., 0., 0.]
        return 0

    def get_servo_angle(self, **options):
        return 0, list(self.joints)

    def set_position(self, *target, **options):
        self.commands.append("TCP")
        self.segments.append((tuple(self.position), tuple(target), options))
        if len(self.segments) == self.fail_move:
            return 12
        self.position = list(target)
        return 0

    def get_position(self):
        return 0, list(self.position)


@pytest.fixture
def station_config():
    return yaml.safe_load((CONFIG_DIRECTORY / "azenta_intellixcap_s1.yaml").read_text())


def configured_station(tmp_path, station_config):
    path = tmp_path / "azenta.yaml"
    path.write_text(json.dumps(station_config))
    return AzentaIntelliXCapS1(config_path=path)


def make_arm(monkeypatch, station):
    sdk = MotionSDK()
    arm = xArmManipulator(sdk=sdk, stations=[station], simulation=True,
                          arm_speed_mm_s=20.)
    # Keep the real entry, SDK motion, feedback, and resumable retreat paths.
    # Collision-setting reports and the capper's dwell use no hardware here.
    monkeypatch.setattr(arm, "_temporary_collision_sensitivity", lambda _: nullcontext())
    monkeypatch.setattr("AFL.automation.manipulate.ufactory_xarm.stations.time.sleep",
                        lambda _: None)
    return arm, sdk


def assert_engage_segment(segment, *, distance_mm, angle_deg, withdrawing=False):
    start, end, options = segment
    delta = [end[i] - start[i] for i in range(3)]
    if withdrawing:
        delta = [-value for value in delta]
    assert math.dist(start[:3], end[:3]) == pytest.approx(distance_mm)
    assert end[1] == pytest.approx(start[1])
    assert math.degrees(math.atan2(delta[0], delta[2])) == pytest.approx(angle_deg)
    assert end[3:] == pytest.approx(start[3:])
    assert options == {"wait": True, "radius": -1, "motion_type": 0, "speed": 20.}


@pytest.mark.parametrize("distance,angle", [(45., 20.), (30., 0.), (60., 35.), (25., -20.)])
@pytest.mark.parametrize("immediate_retreat", [False, True])
def test_decap_approach_and_retreat_follow_configured_line(
    tmp_path, station_config, monkeypatch, distance, angle, immediate_retreat,
):
    station_config["engage_approach"] = {"distance_mm": distance, "angle_deg": angle}
    station = configured_station(tmp_path, station_config)
    arm, sdk = make_arm(monkeypatch, station)

    result = station.decap(arm, dwell_s=0., retreat=immediate_retreat)

    assert result["success"], result
    if not immediate_retreat:
        assert len(sdk.segments) == 2
        assert result["phase"] == "at_target"
        result = arm.retreat()
        assert result["success"], result
    assert result["phase"] == "at_base"
    assert len(sdk.segments) == 4
    assert sdk.segments[1][1][:3] == pytest.approx(station_config["locations"]["engage"]["xyz"])
    assert_engage_segment(sdk.segments[1], distance_mm=distance, angle_deg=angle)
    assert_engage_segment(sdk.segments[2], distance_mm=distance, angle_deg=angle,
                          withdrawing=True)
    assert sdk.segments[2][1] == pytest.approx(sdk.segments[1][0])
    # The taught joint entries still handle station travel, but the old
    # independently calibrated bottom XYZ is no longer a Cartesian waypoint.
    bottom = station_config["locations"]["bottom"]["xyz"]
    assert all(segment[1][:3] != tuple(bottom) for segment in sdk.segments)
    assert sdk.commands == ["joints", "joints", "TCP", "TCP", "TCP", "TCP", "joints"]
    assert arm._station_context is None


def test_final_path_does_not_require_an_independent_bottom_xyz(
    tmp_path, station_config, monkeypatch,
):
    del station_config["locations"]["bottom"]
    station = configured_station(tmp_path, station_config)
    arm, sdk = make_arm(monkeypatch, station)

    result = station.decap(arm, dwell_s=0., retreat=True)

    assert result["success"], result
    assert sdk.segments[1][1][:3] == pytest.approx(station_config["locations"]["engage"]["xyz"])
    assert_engage_segment(sdk.segments[1], distance_mm=45., angle_deg=20.)
    assert_engage_segment(sdk.segments[2], distance_mm=45., angle_deg=20., withdrawing=True)


def test_withdrawal_and_next_cap_use_measured_dwell_endpoint(monkeypatch):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)

    def capper_displacement(_):
        sdk.position[:3] = [sdk.position[i] + shift for i, shift in enumerate((2., 3., -4.))]

    monkeypatch.setattr("AFL.automation.manipulate.ufactory_xarm.stations.time.sleep",
                        capper_displacement)
    result = station.decap(arm, dwell_s=0., retreat=False)
    assert result["success"], result
    measured_engage = tuple(sdk.position)
    assert measured_engage[:3] != sdk.segments[1][1][:3]
    assert arm.retreat()["success"]
    assert sdk.segments[2][0] == measured_engage
    assert_engage_segment(sdk.segments[2], distance_mm=45., angle_deg=20., withdrawing=True)

    monkeypatch.setattr("AFL.automation.manipulate.ufactory_xarm.stations.time.sleep",
                        lambda _: None)
    result = station.cap(arm, dwell_s=0., retreat=True)

    assert result["success"], result
    assert result["vial_capped"] is True
    assert station.has_cap is False
    assert sdk.segments[5][1] == pytest.approx(measured_engage)
    assert_engage_segment(sdk.segments[5], distance_mm=45., angle_deg=20.)
    assert_engage_segment(sdk.segments[6], distance_mm=45., angle_deg=20., withdrawing=True)


@pytest.mark.parametrize("add_height", [False, True])
def test_tcp_correction_translates_segment_without_changing_its_geometry(
    station_config, monkeypatch, add_height,
):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)
    item = Vial("test_vial", height_mm=70.)

    result = station.decap(arm, labware=item, tcp_offset_mm=[5., -2., 3.],
                          use_labware_offset=add_height, dwell_s=0., retreat=True)

    assert result["success"], result
    engage = station_config["locations"]["engage"]["xyz"]
    expected = [engage[0] + 5., engage[1] - 2., engage[2] + 3. + (70. if add_height else 0.)]
    assert sdk.segments[1][1][:3] == pytest.approx(expected)
    assert_engage_segment(sdk.segments[1], distance_mm=45., angle_deg=20.)
    assert_engage_segment(sdk.segments[2], distance_mm=45., angle_deg=20., withdrawing=True)


@pytest.mark.parametrize("geometry,field", [
    (None, "engage_approach"),
    ({}, "distance_mm"),
    ({"distance_mm": 45.}, "angle_deg"),
    ({"distance_mm": 0., "angle_deg": 20.}, "distance_mm"),
    ({"distance_mm": -1., "angle_deg": 20.}, "distance_mm"),
    ({"distance_mm": float("inf"), "angle_deg": 20.}, "distance_mm"),
    ({"distance_mm": True, "angle_deg": 20.}, "distance_mm"),
    ({"distance_mm": "45", "angle_deg": 20.}, "distance_mm"),
    ({"distance_mm": 45., "angle_deg": float("nan")}, "angle_deg"),
    ({"distance_mm": 45., "angle_deg": True}, "angle_deg"),
    ({"distance_mm": 45., "angle_deg": 90.}, "angle_deg"),
    ({"distance_mm": 45., "angle_deg": -90.}, "angle_deg"),
])
def test_invalid_engage_geometry_is_rejected_at_load(tmp_path, station_config, geometry, field):
    station_config["engage_approach"] = geometry

    with pytest.raises(ValueError, match=field):
        configured_station(tmp_path, station_config)


def test_rejected_linear_engage_move_stops_without_joint_fallback(monkeypatch):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)
    sdk.fail_move = 2

    result = station.decap(arm, dwell_s=0., retreat=True)

    assert result["success"] is False
    assert "SDK code 12" in result["message"]
    assert sdk.commands == ["joints", "joints", "TCP", "TCP"]
    assert sdk.segments[-1][2]["motion_type"] == 0
    assert station.has_cap is False
    assert station.post_dwell_tcp_pose is None
    assert arm._station_context is None


def capper_moves_held_vial(sdk, shift=(2., 3., -4.), rotation_deg=(0., 0., 0.)):
    assert sdk.mode == 2, "the capper should only move the arm in a compliant hold"
    sdk.position = [*(sdk.position[i] + shift[i] for i in range(3)),
                    *(sdk.position[3 + i] + rotation_deg[i] for i in range(3))]


@pytest.mark.parametrize("operation", ["decap", "cap"])
def test_hold_at_engage_keeps_grip_compliant_until_finish(monkeypatch, operation):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)
    if operation == "cap":
        station.has_cap = True
        station.post_dwell_tcp_pose = (0.69, 0.04, 0.215, math.pi, 0., 0.)

    result = getattr(station, operation)(arm, dwell_s=30., hold_at_engage=True)

    assert result["success"], result
    assert result["phase"] == "engaged" and result["can_retreat"] is False
    assert len(sdk.segments) == 2
    assert sdk.modes == [2]
    assert arm.status()["compliant"] is True
    assert arm.status()["can_retreat"] is False
    assert station.has_cap is (operation == "cap")
    assert station.last_operation is None
    held_at = tuple(sdk.position)

    capper_moves_held_vial(sdk)
    result = arm.station_operation(station, "finish_engage")

    assert result["success"], result
    assert sdk.modes == [2, 0]
    assert arm.status()["compliant"] is False
    assert result["phase"] == "at_base"
    assert result["vial_capped"] is (operation == "cap")
    assert station.has_cap is (operation == "decap")
    assert station.last_operation == operation
    measured = tuple(held_at[i] + shift for i, shift in enumerate((2., 3., -4.)))
    assert station.post_dwell_tcp_pose[:3] == pytest.approx(
        tuple(value / 1000. for value in measured))
    assert sdk.segments[2][0][:3] == pytest.approx(measured)
    assert_engage_segment(sdk.segments[2], distance_mm=45., angle_deg=20., withdrawing=True)
    assert sdk.commands[-1] == "joints"
    assert arm._station_context is None


def test_finish_engage_can_pause_before_retreat(monkeypatch):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)
    assert station.decap(arm, hold_at_engage=True)["success"]

    result = station.finish_engage(arm, retreat=False)

    assert result["success"], result
    assert result["phase"] == "at_target" and result["can_retreat"] is True
    assert len(sdk.segments) == 2
    assert arm.retreat()["success"]
    assert_engage_segment(sdk.segments[2], distance_mm=45., angle_deg=20., withdrawing=True)
    assert arm._station_context is None


@pytest.mark.parametrize("command", ["retreat", "release", "decap", "move_rail"])
def test_compliant_hold_rejects_other_commands(monkeypatch, command):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)
    assert station.decap(arm, hold_at_engage=True)["success"]

    if command == "move_rail":
        with pytest.raises(RuntimeError, match="finish_engage"):
            arm.move_rail(200.)
    else:
        call = {"retreat": arm.retreat, "release": arm.release,
                "decap": lambda: station.decap(arm)}[command]
        result = call()
        assert result["success"] is False
        assert "finish_engage" in result["message"]
    assert sdk.mode == 2
    assert len(sdk.segments) == 2


def test_finish_engage_refuses_withdrawal_after_wrist_rotation(monkeypatch):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)
    assert station.decap(arm, hold_at_engage=True)["success"]
    capper_moves_held_vial(sdk, rotation_deg=(0., 0., 12.))

    result = station.finish_engage(arm)

    assert result["success"] is False
    assert "rotated 12.0 deg" in result["message"]
    assert sdk.modes == [2, 0]
    assert len(sdk.segments) == 2
    assert station.has_cap is False


@pytest.mark.parametrize("options,match", [
    ({"hold_at_engage": True, "retreat": True}, "finish_engage"),
    ({"hold_at_engage": 1}, "hold_at_engage must be a boolean"),
])
def test_invalid_hold_options_are_rejected_before_motion(monkeypatch, options, match):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)

    result = station.decap(arm, **options)

    assert result["success"] is False
    assert match in result["message"]
    assert sdk.segments == [] and sdk.modes == []


def test_finish_engage_requires_held_operation(monkeypatch):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)

    result = station.finish_engage(arm)

    assert result["success"] is False
    assert "requires a cap/decap held" in result["message"]
    assert sdk.modes == []


class FakeClock:
    def __init__(self, sdk, stale_reports):
        self.now, self.sdk, self.stale_reports = 0., sdk, stale_reports

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        self.stale_reports -= 1
        if self.stale_reports == 0:
            self.sdk.error_code = 0


@pytest.mark.parametrize("configured,expected", [(None, 0), (True, 0), (False, 1)])
def test_engage_hold_motion_detection_comes_from_station_config(
    tmp_path, station_config, monkeypatch, configured, expected,
):
    station_config.pop("engage_hold", None)
    if configured is not None:
        station_config["engage_hold"] = {"motion_detection": configured}
    station = configured_station(tmp_path, station_config)
    arm, sdk = make_arm(monkeypatch, station)

    assert station.decap(arm, hold_at_engage=True)["success"]

    assert sdk.detection_params == [expected]
    assert {"command": "set_mode", "mode": 2,
            "motion_detection": configured is not False} in arm.command_log


def test_packaged_config_disables_manual_mode_motion_detection(monkeypatch):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)

    assert station.engage_hold_motion_detection is False
    assert station.decap(arm, hold_at_engage=True)["success"]
    assert sdk.detection_params == [1]


@pytest.mark.parametrize("value", ["no", 0, None])
def test_invalid_engage_hold_motion_detection_is_rejected(tmp_path, station_config, value):
    station_config["engage_hold"] = {"motion_detection": value}

    with pytest.raises(ValueError, match="motion_detection"):
        configured_station(tmp_path, station_config)


def test_finish_engage_waits_for_stale_hold_error_to_clear_before_withdrawal(monkeypatch):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)
    assert station.decap(arm, hold_at_engage=True)["success"]
    # A fresh read is clean, but the report cache still shows C37 from the
    # hold just after position mode returns.
    sdk.error_code = 37
    clock = FakeClock(sdk, stale_reports=3)
    monkeypatch.setattr("AFL.automation.manipulate.ufactory_xarm.ufactory.time", clock)
    monkeypatch.setattr(sdk, "get_err_warn_code", lambda: (0, [0, 0]))

    result = station.finish_engage(arm)

    assert result["success"], result
    assert clock.now == pytest.approx(.15)
    assert "clean_error" not in sdk.commands
    assert len(sdk.segments) == 4
    assert_engage_segment(sdk.segments[2], distance_mm=45., angle_deg=20., withdrawing=True)


def test_finish_engage_stops_before_motion_on_persistent_controller_error(monkeypatch):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)
    assert station.decap(arm, hold_at_engage=True)["success"]
    sdk.error_code = 22
    monkeypatch.setattr("AFL.automation.manipulate.ufactory_xarm.ufactory.time",
                        FakeClock(sdk, stale_reports=-1))

    result = station.finish_engage(arm)

    assert result["success"] is False
    assert result["failed_step"] == "resume position control at AzentaIntelliXCapS1"
    assert "controller error C22" in result["message"]
    assert "clean_error" not in sdk.commands
    assert len(sdk.segments) == 2
    assert station.has_cap is False
    assert arm.status()["compliant"] is True


@pytest.mark.parametrize("firmware,warns", [((1, 8, 5), True), ((2, 8, 2), False)])
def test_finish_engage_clears_hold_motion_error(monkeypatch, caplog, firmware, warns):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)
    sdk.version_number = firmware
    assert station.decap(arm, hold_at_engage=True)["success"]
    assert ("older than 1.10" in caplog.text) is warns
    sdk.error_code = 37

    result = station.finish_engage(arm)

    assert result["success"], result
    assert sdk.commands.count("clean_error") == 1
    assert sdk.modes == [2, 0, 0]
    assert {"command": "clear_hold_error", "error": 37} in arm.command_log
    assert "Clearing controller error C37" in caplog.text
    assert station.has_cap is True
    assert len(sdk.segments) == 4
    assert_engage_segment(sdk.segments[2], distance_mm=45., angle_deg=20., withdrawing=True)


def test_hold_compliant_holds_away_from_stations_and_resumes(monkeypatch):
    arm, sdk = make_arm(monkeypatch, AzentaIntelliXCapS1())
    sdk.version_number = (2, 8, 2)

    result = arm.hold_compliant(10.)

    assert result["success"], result
    assert sdk.modes == [2, 0]
    assert sdk.detection_params == [1]
    assert result["motion_detection"] is False and result["duration_s"] == 10.
    assert result["tcp_before"] == pytest.approx(result["tcp_after"])
    assert result["hold_errors_cleared"] == []
    assert "clean_error" not in sdk.commands
    assert arm.status()["compliant"] is False
    assert arm.status()["hold_errors_cleared"] == []
    assert sdk.segments == []


def test_hold_compliant_reports_cleared_c37(monkeypatch, caplog):
    arm, sdk = make_arm(monkeypatch, AzentaIntelliXCapS1())
    monkeypatch.setattr("AFL.automation.manipulate.ufactory_xarm.ufactory.time.sleep",
                        lambda _: setattr(sdk, "error_code", 37))

    result = arm.hold_compliant(10., motion_detection=True)

    assert result["success"], result
    assert sdk.detection_params == [0]
    assert result["hold_errors_cleared"] == [37]
    assert arm.status()["hold_errors_cleared"] == [37]
    assert sdk.commands.count("clean_error") == 1
    assert "Clearing controller error C37" in caplog.text
    monkeypatch.setattr("AFL.automation.manipulate.ufactory_xarm.ufactory.time.sleep", lambda _: None)
    assert arm.hold_compliant(1.)["hold_errors_cleared"] == []
    assert arm.status()["hold_errors_cleared"] == [37]


@pytest.mark.parametrize("duration,detection", [(0., False), (61., False), (math.nan, False),
                                                (True, False), ("10", False), (10., "false")])
def test_hold_compliant_rejects_invalid_arguments_without_lockout(monkeypatch, duration, detection):
    arm, sdk = make_arm(monkeypatch, AzentaIntelliXCapS1())

    with pytest.raises(ValueError):
        arm.hold_compliant(duration, motion_detection=detection)

    assert sdk.modes == []
    assert arm.status()["commands_stopped"] is False


def test_hold_compliant_refuses_during_station_hold(monkeypatch):
    station = AzentaIntelliXCapS1()
    arm, sdk = make_arm(monkeypatch, station)
    assert station.decap(arm, hold_at_engage=True)["success"]

    result = arm.hold_compliant(10.)

    assert result["success"] is False
    assert "finish_engage" in result["message"]
    assert sdk.modes == [2]
