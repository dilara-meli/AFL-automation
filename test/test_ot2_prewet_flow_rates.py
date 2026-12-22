"""Prewet cycles use device defaults without changing transfer or mix rates."""

from unittest.mock import Mock

import pytest

from AFL.automation.prepare.OT2HTTPDriver import OT2HTTPDriver
from .test_ot2_tip_policy import _wetting_driver


@pytest.fixture
def reported_rates_driver(monkeypatch):
    driver = _wetting_driver()
    defaults = {"left": {"aspirate": 70, "dispense": 80},
                "right": {"aspirate": 3.78, "dispense": 7.56}}
    instruments = []
    for mount, info in driver.hardware_pipettes.items():
        rates = defaults[mount]
        instruments.append({
            "mount": mount, "instrumentName": info["name"], "instrumentModel": info["model"],
            "serialNumber": f"serial-{mount}",
            "data": {"min_volume": info["min_volume"], "max_volume": info["max_volume"],
                     "aspirateFlowRate": {"value": rates["aspirate"]},
                     "dispenseFlowRate": {"value": rates["dispense"]}},
        })
    response = Mock(status_code=200)
    response.json.return_value = {"data": instruments}
    monkeypatch.setattr("AFL.automation.prepare.OT2HTTPDriver.requests.get", lambda **kwargs: response)
    # Use the real metadata loader, rather than the stub's simplified cache.
    OT2HTTPDriver._update_pipettes(driver)
    return driver, defaults


def wetting_commands(commands):
    start = next(i for i, (name, params) in enumerate(commands)
                 if name == "aspirate" and params.get("wellName") == "B3")
    cycles = commands[start:start + 10]
    assert [name for name, _ in cycles] == ["aspirate", "dispenseInPlace"] + [
        "aspirateInPlace", "dispenseInPlace"] * 4
    return start, cycles


@pytest.mark.parametrize("volume,mount", [(50, "left"), (10, "right")])
def test_stock_override_does_not_change_prewet_rates(reported_rates_driver, volume, mount):
    driver, defaults = reported_rates_driver
    driver.transfer("10A1", "3A1", volume, aspirate_rate=25, dispense_rate=25)
    _, cycles = wetting_commands(driver.executed_commands)
    for name, params in cycles:
        direction = "aspirate" if name.startswith("aspirate") else "dispense"
        assert params["flowRate"] == defaults[mount][direction]
    stock_aspirations = [params for name, params in driver.executed_commands
                        if name == "aspirate" and params.get("wellName") == "A1"]
    assert stock_aspirations
    assert all(params["flowRate"] == 25 for params in stock_aspirations)
    assert driver.pipette_info[mount]["aspirate_flow_rate"] == 25
    assert driver.pipette_info[mount]["dispense_flow_rate"] == 25


def test_sample_mix_prewets_at_defaults_after_stock_rate_override(reported_rates_driver):
    driver, defaults = reported_rates_driver
    driver.set_aspirate_rate(25)
    driver.set_dispense_rate(25)
    result = driver.mix(250, "3A1", repetitions=2, aspirate_rate=50, dispense_rate=50)
    start, cycles = wetting_commands(driver.executed_commands)
    for name, params in cycles:
        direction = "aspirate" if name.startswith("aspirate") else "dispense"
        assert params["flowRate"] == defaults["left"][direction]
    mixing = [(name, params) for name, params in driver.executed_commands[start + 10:]
              if name.startswith(("aspirate", "dispense"))]
    assert len(mixing) == 4
    assert all(params["flowRate"] == 50 for _, params in mixing)
    assert result["completed_cycles"] == 2
    assert driver.pipette_info["left"]["aspirate_flow_rate"] == 25
    assert driver.pipette_info["left"]["dispense_flow_rate"] == 25


def test_missing_device_defaults_do_not_fall_back_to_stock_rates():
    driver = _wetting_driver()
    driver.set_aspirate_rate(25)
    driver.set_dispense_rate(25)
    prewet = driver._tip_prewet_parameters("left")
    assert prewet["aspirate_rate"] == 150
    assert prewet["dispense_rate"] == 300


def test_prewet_enters_and_leaves_water_well_at_well_move_speed():
    driver = _wetting_driver()
    driver.config["well_move_speed"] = 3

    driver.transfer("10A1", "3A1", 50)

    commands = driver.executed_commands
    start = next(i for i, (name, params) in enumerate(commands)
                 if name == "aspirate" and params.get("wellName") == "B3")
    entry = [(name, params.get("wellName"), params.get("speed")) for name, params in commands[start - 3:start]]
    assert entry == [("moveToWell", "B3", None), ("prepareToAspirate", None, None), ("moveToWell", "B3", 3.0)]
    retreat_name, retreat = commands[start + 10]
    assert retreat_name == "moveToWell" and retreat["wellName"] == "B3"
    assert retreat["wellLocation"]["origin"] == "top" and retreat["forceDirect"] is True
    assert retreat["speed"] == 3.0
