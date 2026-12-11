"""Bind identical OT-2 modules to physical slots despite discovery-order changes."""
import copy
import json
from unittest.mock import Mock

import pytest

from .test_ot2_http_driver import StubOT2HTTPDriver


@pytest.fixture
def serial_robot(monkeypatch):
    driver = StubOT2HTTPDriver()
    driver.config["module_serials"] = {"3": "TD-SAMPLE", "10": "TD-STOCK"}
    connected = [
        {"moduleModel": "temperatureModuleV1", "serial": "TD-STOCK", "name": "tempdeck",
         "status": "holding at target", "data": {"currentTemp": 8, "targetTemp": 8}},
        {"moduleModel": "temperatureModuleV1", "serial": "TD-SAMPLE", "name": "tempdeck",
         "status": "holding at target", "data": {"currentTemp": 4, "targetTemp": 4}},
    ]
    loaded, posts, gets = [], [], []
    def response(payload, status=200):
        value = Mock(status_code=status, text=json.dumps(payload))
        value.json.return_value = copy.deepcopy(payload)
        return value
    def get(*, url, **kwargs):
        gets.append(url)
        if url.endswith("/modules"):
            return response({"modules": connected})
        assert url == f"{driver.base_url}/runs/{driver.run_id}"
        return response({"data": {"modules": loaded}})
    def post(*, url, json, **kwargs):
        posts.append(copy.deepcopy(json))
        params = json["data"]["params"]
        assert set(params) == {"model", "location"}  # The native API has no serial selector.
        used = {module["serialNumber"] for module in loaded}
        selected = next(module for module in connected if module["serial"] not in used
                        and driver._module_matches_model(module, params["model"]))
        serial = selected["serial"]
        module_id = f"{driver.run_id}:{serial}"
        loaded.append({"id": module_id, "serialNumber": serial, "model": selected["moduleModel"],
                       "location": params["location"]})
        return response({"data": {"status": "succeeded", "result": {
            "moduleId": module_id, "serialNumber": serial}}}, 201)
    monkeypatch.setattr("AFL.automation.prepare.OT2HTTPDriver.requests.get", get)
    monkeypatch.setattr("AFL.automation.prepare.OT2HTTPDriver.requests.post", post)
    return driver, connected, loaded, posts, gets


def _specs():
    return [{"slot": "3", "name": "temperatureModuleV1"},
            {"slot": "10", "name": "temperatureModuleV1"}]


@pytest.mark.parametrize("reverse", [False, True])
def test_loading_maps_serials_to_slots_in_either_discovery_order(serial_robot, reverse):
    driver, connected, loaded, posts, _ = serial_robot
    if reverse:
        connected.reverse()
    result = driver.load_modules(_specs())
    assert {module["location"]["slotName"]: module["serialNumber"] for module in loaded} == {
        "3": "TD-SAMPLE", "10": "TD-STOCK"}
    assert [post["data"]["params"]["location"]["slotName"] for post in posts] == (
        ["3", "10"] if reverse else ["10", "3"])
    assert result == {"3": "test-run:TD-SAMPLE", "10": "test-run:TD-STOCK"}


def test_single_load_refuses_the_wrong_next_device_before_posting(serial_robot):
    driver, _, _, posts, _ = serial_robot
    with pytest.raises(RuntimeError, match="would select.*TD-STOCK"):
        driver.load_module("temperatureModuleV1", "3")
    assert posts == []


def test_already_loaded_wrong_slot_is_not_reused(serial_robot):
    driver, _, loaded, posts, _ = serial_robot
    driver.config["loaded_modules"]["3"] = ("wrong-uuid", "temperatureModuleV1")
    loaded.append({"id": "wrong-uuid", "serialNumber": "TD-STOCK",
                   "model": "temperatureModuleV1", "location": {"slotName": "3"}})
    with pytest.raises(RuntimeError, match="does not match pinned serial"):
        driver.load_module("temperatureModuleV1", "3")
    assert posts == []


def test_discovery_order_change_stops_before_loading_a_mismatched_module(serial_robot, monkeypatch):
    driver, connected, _, posts, _ = serial_robot
    original = driver._connected_modules
    reads = []
    def changing_order():
        reads.append(True)
        result = original()
        if len(reads) > 1:
            result.reverse()
        return result
    monkeypatch.setattr(driver, "_connected_modules", changing_order)
    with pytest.raises(RuntimeError, match="would select.*TD-SAMPLE"):
        driver.load_modules(_specs())
    assert posts == []


def test_serial_returned_by_robot_is_verified_after_loading(serial_robot, monkeypatch):
    driver, _, _, _, _ = serial_robot
    bad = Mock(status_code=201)
    bad.json.return_value = {"data": {"status": "succeeded",
                                     "result": {"moduleId": "wrong-uuid", "serialNumber": "TD-SAMPLE"}}}
    monkeypatch.setattr("AFL.automation.prepare.OT2HTTPDriver.requests.post", lambda **kwargs: bad)
    with pytest.raises(RuntimeError, match="identity mismatch.*expected TD-STOCK"):
        driver.load_modules(_specs())


@pytest.mark.parametrize("problem", ["missing", "duplicate_connected", "duplicate_pins", "blank_serial"])
def test_invalid_serial_bindings_stop_before_loading(serial_robot, problem):
    driver, connected, _, posts, _ = serial_robot
    if problem == "missing":
        connected.pop()
    elif problem == "duplicate_connected":
        connected.append(copy.deepcopy(connected[0]))
    elif problem == "duplicate_pins":
        driver.config["module_serials"]["3"] = "TD-STOCK"
    else:
        driver.config["module_serials"]["3"] = ""
    with pytest.raises(ValueError):
        driver.load_modules(_specs())
    assert posts == []


def test_run_recreation_preserves_pins_and_reloads_with_new_discovery_order(serial_robot):
    driver, connected, loaded, _, _ = serial_robot
    driver.load_modules(_specs())
    connected.reverse()
    loaded.clear()
    driver.run_id = "replacement-run"
    assert driver._reload_deck_configuration()
    assert driver.config["module_serials"] == {"3": "TD-SAMPLE", "10": "TD-STOCK"}
    assert driver.config["loaded_modules"]["3"][0] == "replacement-run:TD-SAMPLE"
    assert driver.config["loaded_modules"]["10"][0] == "replacement-run:TD-STOCK"


def test_temperature_control_resolves_serials_to_current_uuids(serial_robot):
    driver, connected, loaded, _, _ = serial_robot
    driver.load_modules(_specs())
    driver.run_id = "replacement-run"
    for module in loaded:
        module["id"] = f"new:{module['serialNumber']}"
    commands = []
    def execute(command, params, **kwargs):
        commands.append((command, params))
        selected = next(module for module in loaded if module["id"] == params["moduleId"])
        physical = next(module for module in connected if module["serial"] == selected["serialNumber"])
        physical["data"] = {"currentTemp": params["celsius"], "targetTemp": params["celsius"]}
        return True
    driver._execute_atomic_command = execute
    sample = driver.set_tempmodule_temperature(20, serial_number="TD-SAMPLE")
    stock = driver.set_tempmodule_temperature(8, serial_number="TD-STOCK")
    assert sample["serial"] == "TD-SAMPLE" and sample["currentTemp"] == 20
    assert stock["serial"] == "TD-STOCK" and stock["currentTemp"] == 8
    assert [params["moduleId"] for _, params in commands] == ["new:TD-SAMPLE", "new:TD-STOCK"]
    assert driver.get_tempmodule_status(serial_number="TD-STOCK")["currentTemp"] == 8


def test_conflicting_uuid_and_serial_are_rejected_before_temperature_command(serial_robot):
    driver, _, _, _, _ = serial_robot
    driver.load_modules(_specs())
    with pytest.raises(ValueError, match="does not match serial"):
        driver.set_tempmodule_temperature(4, module_id="test-run:TD-STOCK", serial_number="TD-SAMPLE")
    assert driver.executed_commands == []


def test_two_modules_require_an_explicit_temperature_selector(serial_robot):
    driver, _, _, _, _ = serial_robot
    driver.load_modules(_specs())
    with pytest.raises(ValueError, match="Select module_id or serial_number"):
        driver.set_tempmodule_temperature(4)
    assert driver.executed_commands == []
