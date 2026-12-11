import math

import pytest
import yaml

from AFL.automation.manipulate.ufactory_xarm import UVVis
from AFL.automation.manipulate.ufactory_xarm.labware import Vial
from AFL.automation.manipulate.ufactory_xarm.stations import CONFIG_DIRECTORY, VialTurbidity
from AFL.automation.manipulate.ufactory_xarm.ufactory import xArmManipulator


class MotionSDK:
    connected = True

    def __init__(self, wrist_roll_deg=0.):
        self.entry_position = [100., 150., 300., wrist_roll_deg, 0., 0.]
        self.position = list(self.entry_position)
        self.joints = [0.] * 7
        self.targets = []

    def set_servo_angle(self, *, angle, **options):
        self.joints = list(angle)
        self.position = list(self.entry_position)
        return 0

    def get_servo_angle(self):
        return 0, list(self.joints)

    def set_position(self, *target, **options):
        self.targets.append(tuple(target))
        self.position = list(target)
        return 0

    def get_position(self):
        return 0, list(self.position)


def test_uvvis_defaults_are_separate_from_turbidity():
    uvvis = UVVis()
    turbidity = VialTurbidity()

    assert uvvis.name == "UVVis"
    assert uvvis.linear_rail_position == 600
    assert turbidity.name == "VialTurbidity"
    assert turbidity.linear_rail_position == 350
    assert set(uvvis.available_operations) == {"pick", "place"}
    assert set(turbidity.available_operations) == {"place"}
    assert "MEASURE" in uvvis.locations


@pytest.mark.parametrize("release", [False, True])
@pytest.mark.parametrize("use_labware_offset", [False, True])
@pytest.mark.parametrize("height_mm", [30., 50., 70.])
@pytest.mark.parametrize("wrist_roll_deg", [0., 180.])
def test_uvvis_uses_custom_geometry_and_retraces_placement(
    tmp_path, release, use_labware_offset, height_mm, wrist_roll_deg,
):
    config = yaml.safe_load((CONFIG_DIRECTORY / "uvvis.yaml").read_text())
    config["poses"]["vertical"]["top"] = [10, 20, 30, 40, 50, 60, 70]
    config["locations"]["measure"]["xyz"] = [450, 75, 200]
    config_path = tmp_path / "uvvis.yaml"
    config_path.write_text(yaml.safe_dump(config))
    station = UVVis(config_path=config_path)
    sdk = MotionSDK(wrist_roll_deg)
    arm = xArmManipulator(sdk=sdk, stations=[station], simulation=True)
    vial = Vial("test_vial", height_mm=height_mm)
    arm._capture_attachment(
        vial, (.1, .15, .3, math.radians(wrist_roll_deg), 0., 0.),
        (.1, .15, .3 - height_mm / 1000., 0., 0., 0.), grasp=9.,
    )

    placed = arm.station_operation(
        "UVVis", "place", tcp_offset_mm=[10, -5, 2],
        use_labware_offset=use_labware_offset,
    )

    assert placed["success"], placed
    assert placed["message"] == "UVVis placement completed"
    assert placed["phase"] == "at_target"
    assert arm._rail_position_mm == 600
    assert station.resolve_location("measure")[:3] == pytest.approx((.45, .075, .2))
    target_z = 202 + (height_mm if use_labware_offset else 0.)
    for target, expected in zip(sdk.targets, [(460, 150, 300), (460, 70, 300), (460, 70, target_z)]):
        assert target[:3] == pytest.approx(expected)
    assert len(sdk.targets) == 3

    if release:
        released = arm.release()
        assert released["success"], released
        assert released["phase"] == "released"
        assert arm.attached_labware is None
    else:
        assert arm.attached_labware is vial

    retreated = arm.retreat()

    assert retreated["success"], retreated
    assert retreated["station"] == "UVVis"
    assert retreated["phase"] == "at_base"
    assert arm._station_context is None
    assert len(sdk.targets) == 6
    for target, expected in zip(sdk.targets[3:], [(460, 70, 300), (460, 150, 300), (100, 150, 300)]):
        assert target[:3] == pytest.approx(expected)


@pytest.mark.parametrize("wrist_roll_deg", [0., 180.])
@pytest.mark.parametrize("release_inline", [False, True])
@pytest.mark.parametrize("placement_offset", [(0., 0., 0.), (10., -5., 2.)])
def test_uvvis_pick_restores_released_vial_and_original_grip_geometry(
    tmp_path, wrist_roll_deg, release_inline, placement_offset,
):
    config = yaml.safe_load((CONFIG_DIRECTORY / "uvvis.yaml").read_text())
    config["locations"]["measure"]["xyz"] = [450, 75, 200]
    path = tmp_path / "uvvis.yaml"
    path.write_text(yaml.safe_dump(config))
    station = UVVis(config_path=path)
    sdk = MotionSDK(wrist_roll_deg)
    arm = xArmManipulator(sdk=sdk, stations=[station], simulation=True)
    vial = Vial("roundtrip", height_mm=50.)
    # Include measured XYZ grip offsets: using height alone cannot restore this grip.
    arm._capture_attachment(
        vial, (.1, .15, .3, math.radians(wrist_roll_deg), 0., 0.),
        (.095, .142, .255, 0., 0., 0.), grasp=5.,
    )
    original_attachment = arm._attachment
    placed = arm.station_operation(
        "UVVis", "place", labware=vial, release=release_inline,
        retreat=release_inline, tcp_offset_mm=placement_offset,
    )
    assert placed["success"], placed
    placement_target = sdk.targets[2]
    if not release_inline:
        assert arm.release()["success"]
        assert arm.retreat()["success"]
    assert arm.attached_labware is None
    assert arm._station_context is None

    picked = arm.station_operation("UVVis", "pick", labware=vial, retreat=True)

    assert picked["success"], picked
    assert picked["phase"] == "at_base"
    assert arm.attached_labware is vial
    assert arm._attachment.grasp == original_attachment.grasp
    assert arm._attachment.tcp_to_object == pytest.approx(original_attachment.tcp_to_object)
    assert arm._station_context is None
    assert vial.name not in arm._placements
    assert sdk.targets[8] == pytest.approx(placement_target)
    for target, expected in zip(sdk.targets[9:], sdk.targets[3:6]):
        assert target == pytest.approx(expected)


def test_uvvis_pick_without_a_saved_placement_fails_before_moving():
    station = UVVis()
    sdk = MotionSDK()
    arm = xArmManipulator(sdk=sdk, stations=[station], simulation=True)
    result = arm.station_operation("UVVis", "pick", labware=Vial("unknown"))
    assert result["success"] is False
    assert "saved placement" in result["message"]
    assert sdk.targets == []


def test_uvvis_pick_with_an_attached_vial_fails_before_moving():
    station = UVVis()
    sdk = MotionSDK()
    arm = xArmManipulator(sdk=sdk, stations=[station], simulation=True)
    vial = Vial("held", height_mm=50.)
    arm._capture_attachment(vial, (.1, .15, .3, 0., 0., 0.), (.1, .15, .25, 0., 0., 0.), grasp=9.)
    result = arm.station_operation("UVVis", "pick", labware=vial)
    assert result["success"] is False
    assert "empty gripper" in result["message"]
    assert arm.attached_labware is vial
    assert sdk.targets == []


def test_failed_uvvis_grasp_preserves_placement_and_stops_before_retreat(monkeypatch):
    station = UVVis()
    sdk = MotionSDK()
    arm = xArmManipulator(sdk=sdk, stations=[station], simulation=True)
    vial = Vial("grasp_failure", height_mm=50.)
    arm._capture_attachment(vial, (.1, .15, .3, 0., 0., 0.), (.1, .15, .25, 0., 0., 0.), grasp=9.)
    assert arm.station_operation("UVVis", "place", labware=vial, release=True, retreat=True)["success"]
    original_set_gripper = arm._set_gripper

    def fail_closing(*, opened, **kwargs):
        if not opened:
            raise RuntimeError("gripper did not close")
        return original_set_gripper(opened=opened, **kwargs)

    monkeypatch.setattr(arm, "_set_gripper", fail_closing)
    result = arm.station_operation("UVVis", "pick", labware=vial, retreat=True)
    assert result["success"] is False
    assert "gripper did not close" in result["message"]
    assert arm.attached_labware is None
    assert arm._placements[vial.name].station is station
    assert len(sdk.targets) == 9
    assert arm._command_error is not None


@pytest.mark.parametrize("wrist_roll_deg", [0., 180.])
@pytest.mark.parametrize("placement_offset,pickup_offset", [
    ((10., -5., 2.), (0., 0., 0.)),
    ((10., -5., 2.), (-3., 4., -6.)),
    ((10., -5., 2.), (10., -5., 2.)),
    ((0., 0., 0.), (-3., 4., -6.)),
])
def test_uvvis_pick_offset_is_independent_of_placement_and_preserves_vial_pose(
    tmp_path, wrist_roll_deg, placement_offset, pickup_offset,
):
    config = yaml.safe_load((CONFIG_DIRECTORY / "uvvis.yaml").read_text())
    config["locations"]["measure"]["xyz"] = [450, 75, 200]
    path = tmp_path / "uvvis.yaml"
    path.write_text(yaml.safe_dump(config))
    station = UVVis(config_path=path)
    sdk = MotionSDK(wrist_roll_deg)
    arm = xArmManipulator(sdk=sdk, stations=[station], simulation=True)
    vial = Vial("independent_offsets", height_mm=50.)
    arm._capture_attachment(
        vial, (.1, .15, .3, math.radians(wrist_roll_deg), 0., 0.),
        (.095, .142, .255, 0., 0., 0.), grasp=5.,
    )
    placed = arm.station_operation(
        "UVVis", "place", labware=vial, release=True, retreat=True,
        tcp_offset_mm=list(placement_offset),
    )
    assert placed["success"], placed
    assert sdk.targets[2][:3] == pytest.approx(
        tuple(base + offset for base, offset in zip((450., 75., 200.), placement_offset)))
    placed_pose = arm._placements[vial.name].pose

    picked = arm.station_operation(
        "UVVis", "pick", labware=vial, tcp_offset_mm=list(pickup_offset), retreat=True,
    )

    assert picked["success"], picked
    assert sdk.targets[8][:3] == pytest.approx(
        tuple(base + offset for base, offset in zip((450., 75., 200.), pickup_offset)))
    # The new grip must describe the vial at its actual placed pose.
    pickup_tcp = (*(value / 1000. for value in sdk.targets[8][:3]),
                  *(math.radians(value) for value in sdk.targets[8][3:]))
    assert arm._compose_pose(pickup_tcp, arm._attachment.tcp_to_object) == pytest.approx(placed_pose)
    assert arm.attached_labware is vial
    assert vial.name not in arm._placements
    assert arm._station_context is None
    assert sdk.targets[9][:3] == pytest.approx((450. + pickup_offset[0], 75. + pickup_offset[1], 300.))
    assert sdk.targets[10][:3] == pytest.approx((450. + pickup_offset[0], 150., 300.))
    assert sdk.targets[11][:3] == pytest.approx((100., 150., 300.))


@pytest.mark.parametrize("offset", [(1., 2.), (0., 0., math.nan),
                                    (math.inf, 0., 0.), ("bad", 0., 0.), "1,2,3"])
def test_invalid_uvvis_pick_offset_fails_before_moving_and_keeps_placement(offset):
    station = UVVis()
    sdk = MotionSDK()
    arm = xArmManipulator(sdk=sdk, stations=[station], simulation=True)
    vial = Vial("invalid_offset", height_mm=50.)
    arm._capture_attachment(vial, (.1, .15, .3, 0., 0., 0.), (.1, .15, .25, 0., 0., 0.), grasp=9.)
    assert arm.station_operation("UVVis", "place", labware=vial, release=True, retreat=True)["success"]
    previous_targets = list(sdk.targets)
    placement = arm._placements[vial.name]

    picked = arm.station_operation("UVVis", "pick", labware=vial, tcp_offset_mm=offset, retreat=True)

    assert picked["success"] is False
    assert "tcp_offset_mm" in picked["message"]
    assert sdk.targets == previous_targets
    assert arm.attached_labware is None
    assert arm._placements[vial.name] is placement
    assert vial.name in station._pickup_attachments
