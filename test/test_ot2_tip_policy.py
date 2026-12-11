"""Tip disposal and water pre-wetting command-order regressions."""
from types import SimpleNamespace

import pytest

from .test_ot2_http_driver import _configured_driver, _pipette_info
from .test_ot2_prepare_metadata import StubOT2Prepare


def _wetting_driver():
    driver = _configured_driver()
    driver.hardware_pipettes["right"] = _pipette_info(
        "right", "right-id", min_volume=1, max_volume=20)
    driver.config["loaded_instruments"]["right"] = {
        "name": "p20_single_gen2", "pipette_id": "right-id", "tip_racks": ["tiprack-right"]}
    driver.config["loaded_labware"]["2"] = (
        "tiprack-right", "opentrons_96_tiprack_20ul",
        {"definition": {"wells": {"A1": {}, "A2": {}}}})
    driver.config["available_tips"]["right"] = [("tiprack-right", "A1"), ("tiprack-right", "A2")]
    driver._update_pipettes()
    driver._update_pipette_ranges()
    driver.config.update(
        discard_tips=True,
        tip_prewet={"location": "10B3", "repetitions": 5,
                    "volume_ul": {"left": 250, "right": 20}},
        transfer_plan={"mode": "volume_threshold", "small_max_ul": 20,
                       "large_max_ul": 300, "headroom_ul": 10})
    driver.get_wells = lambda location: [
        {"labwareId": f"labware-{location[:-2]}", "wellName": location[-2:]}]
    return driver


@pytest.mark.parametrize("volume,mount,aliquots,mix_after", [
    (10, "right", 1, None), (572, "left", 2, None), (326, "left", 2, [6, 250])])
def test_same_mount_plan_wets_one_tip_and_discards_after_all_aliquots(
        volume, mount, aliquots, mix_after):
    driver = _wetting_driver()
    result = driver.transfer("10A1", "3A1", volume, mix_after=mix_after,
                             drop_tip=False, return_tip=True, tip_location="1A1")
    assert result["options"]["drop_tip"] is True
    assert result["options"]["return_tip"] is False
    commands = driver.executed_commands
    assert sum(name == "pickUpTip" for name, _ in commands) == 1
    assert sum(name == "dropTipInPlace" for name, _ in commands) == 1
    assert not driver.has_tip
    for index, (name, params) in enumerate(commands):
        if name != "pickUpTip":
            continue
        wetting = commands[index + 1:index + 11]
        assert [name for name, _ in wetting] == ["aspirate", "dispenseInPlace"] + [
            "aspirateInPlace", "dispenseInPlace"] * 4
        assert wetting[0][1]["wellName"] == "B3"
        assert wetting[0][1]["labwareId"] == "labware-10"
        assert all(params["volume"] == (250 if mount == "left" else 20)
                   for _, params in wetting)
        assert all(params["pipetteId"] == f"{mount}-id" for _, params in wetting)
        assert commands[index + 11][0] == "aspirate"
        assert commands[index + 11][1]["wellName"] == "A1"
    sample_mixes = [params for name, params in commands
                    if name == "aspirate" and params.get("labwareId") == "labware-3"]
    assert len(sample_mixes) == (6 if mix_after else 0)
    stock_aspirations = [params for name, params in commands
                        if name == "aspirate" and params.get("labwareId") == "labware-10"
                        and params.get("wellName") == "A1"]
    assert len(stock_aspirations) == aliquots
    assert commands[-1][0] == "dropTipInPlace"
    assert len(driver.config["available_tips"][mount]) == 1


def test_standalone_sample_mix_discards_attached_tip_then_wets_new_tip():
    driver = _wetting_driver()
    driver.pickup_tip("1A1")
    driver.config["reserved_stock_tips"] = ["1A1"]
    driver.executed_commands.clear()
    result = driver.mix(250, "3A1", repetitions=6, drop_tip=False)
    names = [name for name, _ in driver.executed_commands]
    assert names.index("dropTipInPlace") < names.index("pickUpTip")
    assert names.count("dropTipInPlace") == 2
    assert names.count("pickUpTip") == 1
    aspirations = [params for name, params in driver.executed_commands if name == "aspirate"]
    assert [params["labwareId"] for params in aspirations] == ["labware-10", "labware-3"]
    assert result["completed_cycles"] == 6
    assert result["tip_dropped"] is True
    assert not driver.has_tip
    assert driver.config["available_tips"]["left"] == []


@pytest.mark.parametrize("operation", ["transfer", "mix"])
@pytest.mark.parametrize("change", [
    {"repetitions": 0}, {"repetitions": True}, {"volume_ul": 301},
    {"volume_ul": float("nan")}, {"volume_ul": {"right": 20}}, {"location": ""}])
def test_invalid_wetting_stops_before_tip_pickup(change, operation):
    driver = _wetting_driver()
    driver.config["tip_prewet"].update(change)
    with pytest.raises(ValueError, match="tip_prewet"):
        if operation == "transfer":
            driver.transfer("10A1", "3A1", 50)
        else:
            driver.mix(250, "3A1")
    assert driver.executed_commands == []


@pytest.mark.parametrize("operation", ["transfer", "mix"])
def test_prewetting_failure_stops_before_contact_with_stock_or_sample(operation):
    driver = _wetting_driver()
    execute = driver._execute_atomic_command
    def fail(command, params, **kwargs):
        if command == "aspirateInPlace":
            raise RuntimeError("water cycle failed")
        return execute(command, params, **kwargs)
    driver._execute_atomic_command = fail
    with pytest.raises(RuntimeError, match="water cycle failed"):
        if operation == "transfer":
            driver.transfer("10A1", "3A1", 50)
        else:
            driver.mix(250, "3A1", repetitions=6)
    assert driver.has_tip
    assert all(params.get("wellName", "B3") == "B3"
               for name, params in driver.executed_commands if name == "aspirate")
    assert not any(name == "dropTipInPlace" for name, _ in driver.executed_commands)


def test_disposal_policy_bypasses_stock_tip_reuse_in_preparation():
    driver = StubOT2Prepare()
    driver.config.update(discard_tips=True, stock_tip_locations={"Water": ["1A1"]})
    driver.config["stock_transfer_params"]["Water"].update(
        drop_tip=False, return_tip=True, tip_location="1A1")
    balanced = SimpleNamespace(protocol=[SimpleNamespace(source="1A1", volume=50, tip_location="1A1")])
    assert driver.execute_preparation({}, balanced, "3A1")
    params = driver.transfer_calls[0]["kwargs"]
    assert params["drop_tip"] is True
    assert params["return_tip"] is False
    assert params["force_new_tip"] is False
    assert "tip_location" not in params
    assert driver.config["stock_tip_reservations"] == {}


def test_disposal_flag_rejects_truthy_strings():
    driver = _wetting_driver()
    driver.config["discard_tips"] = "False"
    with pytest.raises(ValueError, match="discard_tips must be a boolean"):
        driver.transfer("10A1", "3A1", 50)
    assert driver.executed_commands == []


def test_wetting_does_not_return_a_reusable_stock_tip_to_water():
    driver = _wetting_driver()
    driver.config["discard_tips"] = False
    with pytest.raises(ValueError, match="without stock-tip reuse"):
        driver.transfer("10A1", "3A1", 50, drop_tip=False, return_tip=True, tip_location="1A1")
    assert driver.executed_commands == []


@pytest.mark.parametrize("operation", ["transfer", "mix"])
def test_disposal_never_drops_tip_at_sample_when_movement_to_trash_fails(operation):
    driver = _wetting_driver()
    execute = driver._execute_atomic_command
    def fail(command, params, **kwargs):
        if command == "moveToAddressableAreaForDropTip":
            raise RuntimeError("trash unavailable")
        return execute(command, params, **kwargs)
    driver._execute_atomic_command = fail
    with pytest.raises(RuntimeError, match="movement to trash failed"):
        if operation == "transfer":
            driver.transfer("10A1", "3A1", 50)
        else:
            driver.mix(250, "3A1")
    assert driver.has_tip
    assert not any(name == "dropTipInPlace" for name, _ in driver.executed_commands)


def test_prewetting_precedes_stock_mix_before_transfer():
    driver = _wetting_driver()
    driver.transfer("10A1", "3A1", 50, mix_before=[3, 30])
    aspirations = [params for name, params in driver.executed_commands if name == "aspirate"]
    assert [(params["wellName"], params["volume"]) for params in aspirations] == [
        ("B3", 250), ("A1", 30), ("A1", 30), ("A1", 30), ("A1", 50)]


def _default_wetting_driver():
    driver = _wetting_driver()
    driver.hardware_pipettes = {
        "left": _pipette_info("left", "left-id", min_volume=1, max_volume=20),
        "right": _pipette_info("right", "right-id", min_volume=30, max_volume=300),
    }
    for mount, slot, size in (("left", "1", 20), ("right", "2", 300)):
        driver.config["loaded_instruments"][mount]["name"] = f"p{size}_single"
        rack_id, _, definition = driver.config["loaded_labware"][slot]
        driver.config["loaded_labware"][slot] = (rack_id, f"opentrons_96_tiprack_{size}ul", definition)
    driver.config["tip_prewet"]["volume_ul"] = {"left": 20, "right": 250}
    driver.config["transfer_plan"] = {"mode": "accuracy"}
    driver._update_pipettes()
    driver._update_pipette_ranges()
    return driver


@pytest.mark.parametrize("prewet", [True, False])
def test_default_water_plan_uses_one_tip_per_pipette(prewet):
    driver = _default_wetting_driver()
    if not prewet:
        driver.config["tip_prewet"] = None
    result = driver.transfer("10B1", "3A1", 354, force_new_tip=True)
    assert [(step["mount"], step["volume_ul"]) for step in result["pipette_plan"]] == [
        ("left", 20), ("left", 20), ("left", 14), ("right", 300)]
    commands = driver.executed_commands
    pickups = [(index, params["pipetteMount"]) for index, (name, params) in enumerate(commands)
               if name == "pickUpTip"]
    assert [mount for _, mount in pickups] == ["left", "right"]
    drops = [index for index, (name, _) in enumerate(commands) if name == "dropTipInPlace"]
    assert len(drops) == 2
    stock_aspirations = [(index, params) for index, (name, params) in enumerate(commands)
                         if name == "aspirate" and params.get("wellName") == "B1"]
    assert [params["volume"] for _, params in stock_aspirations] == [20, 20, 14, 300]
    assert stock_aspirations[2][0] < drops[0] < pickups[1][0]
    assert stock_aspirations[3][0] < drops[1]
    wettings = [params for name, params in commands
                if name == "aspirate" and params.get("wellName") == "B3"]
    assert [(params["pipetteId"], params["volume"]) for params in wettings] == (
        [("left-id", 20), ("right-id", 250)] if prewet else [])
    assert sum(name == "aspirateInPlace" for name, _ in commands) == (8 if prewet else 0)
    assert sum(name == "dispenseInPlace" for name, _ in commands) == (10 if prewet else 0)
    assert {mount: len(tips) for mount, tips in driver.config["available_tips"].items()} == {
        "left": 1, "right": 1}
    assert not driver.has_tip


def test_new_stock_plan_uses_a_new_tip():
    driver = _default_wetting_driver()
    driver.transfer("10A2", "3A1", 27)
    driver.transfer("10A3", "3A1", 28)
    commands = driver.executed_commands
    pickups = [params for name, params in commands if name == "pickUpTip"]
    assert [params["wellName"] for params in pickups] == ["A1", "A2"]
    assert sum(name == "dropTipInPlace" for name, _ in commands) == 2
    assert sum(name == "aspirate" and params.get("wellName") == "B3"
               for name, params in commands) == 2
    assert not driver.has_tip


def test_retained_tip_is_cleared_before_wetting_at_start_of_next_plan():
    driver = _default_wetting_driver()
    driver.config["discard_tips"] = False
    driver.transfer("10A2", "3A1", 27, drop_tip=False)
    assert driver.has_tip
    driver.executed_commands.clear()
    driver.transfer("10A3", "3A1", 28, drop_tip=False)
    names = [name for name, _ in driver.executed_commands]
    assert names.index("dropTipInPlace") < names.index("pickUpTip") < names.index("aspirate")
    assert names.count("pickUpTip") == names.count("dropTipInPlace") == 1
    assert driver.has_tip
