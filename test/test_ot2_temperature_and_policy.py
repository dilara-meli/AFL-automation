import importlib
from unittest.mock import patch
import pytest

ot2 = importlib.import_module("AFL.automation.prepare.OT2HTTPDriver")

def test_whole_volume_and_headroom():
    driver = object.__new__(ot2.OT2HTTPDriver)
    driver.config = {'transfer_plan': {'mode': 'volume_threshold', 'small_max_ul': 20,
                                     'large_max_ul': 300, 'headroom_ul': 10}}
    driver._available_pipette_options = lambda: [
        {'name': 'p20', 'min_volume': 1, 'max_volume': 20},
        {'name': 'p300', 'min_volume': 20, 'max_volume': 300}]
    for amount, expected in ((12, [('p20', 12)]), (28, [('p300', 28)]),
                             (326, [('p300', 163), ('p300', 163)]),
                             (572, [('p300', 286), ('p300', 286)])):
        assert [(p['pipette']['name'], p['volume_ul']) for p in driver._plan_transfer(amount)] == expected
    driver._available_pipette_options = lambda: [{'max_volume': 20, 'min_volume': 1}]
    with pytest.raises(ValueError):
        driver._plan_transfer(28)

def test_independent_module_feedback_and_missing_temperature():
    driver = object.__new__(ot2.OT2HTTPDriver)
    driver.app = None
    driver.headers, driver.base_url = {}, 'http://example.invalid'
    calls = []
    driver._execute_atomic_command = lambda command, params, **kwargs: calls.append(params)
    modules = {'modules': [{'id': 'stock', 'name': 'tempdeck', 'data': {'currentTemp': 8, 'targetTemp': 8}},
                           {'id': 'sample', 'name': 'tempdeck', 'data': {'currentTemp': 37, 'targetTemp': 37}}]}
    with patch.object(ot2.requests, 'get') as get, patch.object(ot2.time, 'sleep'):
        get.return_value.json.return_value = modules
        with patch.object(driver, 'log_info') as log_info, \
                patch.object(ot2.time, 'monotonic', side_effect=[100.0, 142.5, 322.5]):
            assert driver.set_tempmodule_temperature(37, module_id='sample', hold_time=180)['currentTemp'] == 37
        done = log_info.call_args_list[-1].args[0]
        assert 'reached 37 C' in done and 'in 42.5 s' in done and 'held 180 s (total 222.5 s)' in done
        assert driver.get_tempmodule_status(module_id='stock')['currentTemp'] == 8
        assert calls == [{'moduleId': 'sample', 'celsius': 37}]
        with pytest.raises(ValueError):
            driver.get_tempmodule_status()
    driver.get_tempmodule_status = lambda **kwargs: {'currentTemp': None, 'targetTemp': 30}
    with patch.object(ot2.time, 'monotonic', side_effect=[0, 0, 1]), patch.object(ot2.time, 'sleep'):
        with pytest.raises(TimeoutError):
            driver.set_tempmodule_temperature(30, module_id='sample', timeout_s=1)



def test_split_transfer_mixes_only_after_final_aliquot():
    from .test_ot2_http_driver import _configured_driver
    driver = _configured_driver()
    driver.config["transfer_plan"] = {"mode": "volume_threshold", "small_max_ul": 20,
                                      "large_max_ul": 300, "headroom_ul": 10}
    result = driver.transfer("1A1", "1A2", 326, mix_after=[6, 250], air_gap=5)
    assert result["subtransfers_ul"] == [163, 163]
    liquid_aspirations = [params["volume"] for name, params in driver.executed_commands if name == "aspirate"]
    assert liquid_aspirations == [163, 5, 163, 5] + [250] * 6
