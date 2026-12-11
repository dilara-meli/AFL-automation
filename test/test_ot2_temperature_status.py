"""Regression checks for run UUIDs and serial-only physical module status."""
import copy
from unittest.mock import Mock

import pytest
import requests

from AFL.automation.prepare.OT2HTTPDriver import OT2HTTPDriver


@pytest.fixture
def serial_modules(monkeypatch):
    driver = object.__new__(OT2HTTPDriver)
    driver.run_id = "current-run"
    driver.base_url, driver.headers = "http://ot2.test", {}
    driver.log_info = Mock()
    # /modules on the real OT-2 identifies devices by serial, without an id.
    hardware = {"modules": [
        {"name": "tempdeck", "moduleModel": "temperatureModuleV1", "serial": "TD-STOCK",
         "status": "holding at target", "data": {"currentTemp": 8, "targetTemp": 8}},
        {"name": "tempdeck", "moduleModel": "temperatureModuleV1", "serial": "TD-SAMPLE",
         "status": "holding at target", "data": {"currentTemp": 37, "targetTemp": 37}},
    ]}
    run = {"data": {"modules": [
        {"id": "sample-uuid", "model": "temperatureModuleV1",
         "location": {"slotName": "3"}, "serialNumber": "TD-SAMPLE"},
        {"id": "stock-uuid", "model": "temperatureModuleV1",
         "location": {"slotName": "10"}, "serialNumber": "TD-STOCK"},
    ]}}
    calls = []
    def get(*, url, **kwargs):
        calls.append(url)
        payload = {f"{driver.base_url}/modules": hardware,
                   f"{driver.base_url}/runs/{driver.run_id}": run}[url]
        response = Mock()
        response.json.return_value = copy.deepcopy(payload)
        return response
    monkeypatch.setattr("AFL.automation.prepare.OT2HTTPDriver.requests.get", get)
    return driver, hardware, run, calls


def test_run_uuid_selects_the_correct_serial_without_using_response_order(serial_modules):
    driver, _, _, calls = serial_modules
    sample = driver.get_tempmodule_status(module_id="sample-uuid")
    stock = driver.get_tempmodule_status(module_id="stock-uuid")
    assert (sample["module_id"], sample["serial"], sample["currentTemp"]) == (
        "sample-uuid", "TD-SAMPLE", 37)
    assert (stock["module_id"], stock["serial"], stock["currentTemp"]) == (
        "stock-uuid", "TD-STOCK", 8)
    assert calls == [f"{driver.base_url}/modules", f"{driver.base_url}/runs/current-run"] * 2
    with pytest.raises(ValueError, match="Select a module_id"):
        driver.get_tempmodule_status()


def test_setpoint_wait_and_dwell_keep_using_the_requested_run_uuid(serial_modules, monkeypatch):
    driver, _, _, _ = serial_modules
    commands = []
    driver._execute_atomic_command = lambda command, params, **kwargs: commands.append((command, params))
    sleep = Mock()
    monkeypatch.setattr("AFL.automation.prepare.OT2HTTPDriver.time.sleep", sleep)
    result = driver.set_tempmodule_temperature(8, module_id="stock-uuid", hold_time=180)
    assert result["module_id"] == "stock-uuid"
    assert result["currentTemp"] == result["targetTemp"] == 8
    assert commands == [("temperatureModule/setTargetTemperature", {"moduleId": "stock-uuid", "celsius": 8})]
    sleep.assert_called_once_with(180)
    assert driver.get_tempmodule_status(module_id="sample-uuid")["currentTemp"] == 37


@pytest.mark.parametrize("problem", ["unknown_uuid", "missing_serial", "disconnected", "duplicate_serial",
                                   "duplicate_uuid", "wrong_module_type", "no_run"])
def test_unresolvable_module_never_uses_another_modules_feedback(serial_modules, problem):
    driver, hardware, run, _ = serial_modules
    if problem == "unknown_uuid":
        run["data"]["modules"][1]["id"] = "another-uuid"
    elif problem == "missing_serial":
        del run["data"]["modules"][1]["serialNumber"]
    elif problem == "disconnected":
        hardware["modules"] = hardware["modules"][1:]
    elif problem == "duplicate_serial":
        hardware["modules"].append(copy.deepcopy(hardware["modules"][0]))
    elif problem == "duplicate_uuid":
        run["data"]["modules"].append(copy.deepcopy(run["data"]["modules"][1]))
    elif problem == "wrong_module_type":
        hardware["modules"][0].update(name="heaterShaker", moduleModel="heaterShakerModuleV1")
    else:
        driver.run_id = None
    with pytest.raises(ValueError):
        driver.get_tempmodule_status(module_id="stock-uuid")


def test_serial_only_single_module_status_does_not_require_a_run(serial_modules):
    driver, hardware, _, calls = serial_modules
    hardware["modules"] = hardware["modules"][:1]
    driver.run_id = None
    result = driver.get_tempmodule_status()
    assert result["serial"] == result["module_id"] == "TD-STOCK"
    assert result["currentTemp"] == 8
    assert calls == [f"{driver.base_url}/modules"]


def test_existing_module_ids_remain_supported_without_a_run_lookup(serial_modules):
    driver, hardware, _, calls = serial_modules
    hardware["modules"][0]["id"] = "stock-uuid"
    assert driver.get_tempmodule_status(module_id="stock-uuid")["currentTemp"] == 8
    driver.run_id = "replacement-run"
    assert calls == [f"{driver.base_url}/modules"]


def test_mapping_refreshes_after_a_run_changes(serial_modules):
    driver, hardware, run, _ = serial_modules
    assert driver.get_tempmodule_status(module_id="stock-uuid")["currentTemp"] == 8
    run["data"]["modules"][1].update(id="new-stock-uuid", serialNumber="TD-REPLACEMENT")
    hardware["modules"][0].update(serial="TD-REPLACEMENT", data={"currentTemp": 10, "targetTemp": 10})
    assert driver.get_tempmodule_status(module_id="new-stock-uuid")["currentTemp"] == 10
    with pytest.raises(ValueError):
        driver.get_tempmodule_status(module_id="stock-uuid")


def test_run_status_http_errors_propagate(serial_modules, monkeypatch):
    driver, _, _, _ = serial_modules
    get = requests.get
    error = Mock()
    error.raise_for_status.side_effect = requests.HTTPError("run unavailable")
    def fail_run(*, url, **kwargs):
        return error if "/runs/" in url else get(url=url, **kwargs)
    monkeypatch.setattr("AFL.automation.prepare.OT2HTTPDriver.requests.get", fail_run)
    with pytest.raises(requests.HTTPError, match="run unavailable"):
        driver.get_tempmodule_status(module_id="stock-uuid")
