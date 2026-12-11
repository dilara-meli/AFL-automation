"""Queued temperature commands select deck slots from the active run."""

import copy

import pytest

from AFL.automation.APIServer.Driver import Driver
from .test_ot2_module_serial_binding import _specs, serial_robot


@pytest.mark.parametrize("slot, serial, target", [(3, "TD-SAMPLE", 30), ("10", "TD-STOCK", 8)])
@pytest.mark.parametrize("reverse", [False, True])
def test_queued_setpoint_selects_slot_in_current_run(serial_robot, slot, serial, target, reverse):
    driver, connected, loaded, _, _ = serial_robot
    if reverse:
        connected.reverse()
    driver.load_modules(_specs())
    # A saved client UUID and loaded_modules cache can belong to an older run.
    driver.run_id = "replacement-run"
    for module in loaded:
        module["id"] = f"replacement:{module['serialNumber']}"
    commands = []

    def execute(command, params, **kwargs):
        commands.append((command, params))
        selected = next(module for module in loaded if module["id"] == params["moduleId"])
        hardware = next(module for module in connected if module["serial"] == selected["serialNumber"])
        hardware["data"] = {"currentTemp": params["celsius"], "targetTemp": params["celsius"]}

    driver._execute_atomic_command = execute
    result = Driver.execute(driver, task_name="set_tempmodule_temperature", slot=slot, temperature_c=target)
    assert commands == [("temperatureModule/setTargetTemperature",
                         {"moduleId": f"replacement:{serial}", "celsius": target})]
    assert result["serial"] == serial
    assert result["currentTemp"] == result["targetTemp"] == target


@pytest.mark.parametrize("problem", ["unknown_slot", "wrong_type", "duplicate_slot", "missing_uuid",
                                   "wrong_pin", "conflicting_uuid", "conflicting_serial"])
def test_invalid_slot_selection_never_submits_temperature_command(serial_robot, problem):
    driver, _, loaded, _, _ = serial_robot
    driver.load_modules(_specs())
    selected = next(module for module in loaded if module["location"]["slotName"] == "3")
    kwargs = {"slot": "3"}
    if problem == "unknown_slot":
        kwargs["slot"] = "6"
    elif problem == "wrong_type":
        selected["model"] = "heaterShakerModuleV1"
    elif problem == "duplicate_slot":
        loaded.append(copy.deepcopy(selected))
    elif problem == "missing_uuid":
        del selected["id"]
    elif problem == "wrong_pin":
        selected["serialNumber"] = "TD-STOCK"
    elif problem == "conflicting_uuid":
        kwargs["module_id"] = "test-run:TD-STOCK"
    else:
        kwargs["serial_number"] = "TD-STOCK"
    with pytest.raises(ValueError):
        driver.set_tempmodule_temperature(30, **kwargs)
    assert driver.executed_commands == []


@pytest.mark.parametrize("slot", [None, "", True, 3.5])
def test_invalid_slot_values(serial_robot, slot):
    driver, _, _, _, _ = serial_robot
    driver.load_modules(_specs())
    with pytest.raises(ValueError):
        driver.set_tempmodule_temperature(30, slot=slot)
    assert driver.executed_commands == []
