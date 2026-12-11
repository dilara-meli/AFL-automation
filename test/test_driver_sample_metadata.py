"""Preserve first-use sample metadata across queued tasks and Tiled writes."""
import importlib
from unittest.mock import Mock

import xarray as xr

from AFL.automation.APIServer.Driver import Driver
from AFL.automation.APIServer.data.DataPacket import DataPacket
from AFL.automation.APIServer.data.DataTrashcan import DataTrashcan


def _driver(packet=None):
    driver = object.__new__(Driver)
    driver.data = DataTrashcan() if packet is None else packet
    return driver


def test_first_temperature_measurement_keeps_new_metadata_after_set_sample_finalizes():
    driver = _driver()
    driver.set_sample('vial', sample_uuid='SAM-prepared', vial_uuid='VIAL-1')
    driver.data.finalize()
    first_measurement = {
        'composition': {'BSA': 68.199, 'YCl3': 62.233333333333334},
        'design_space': {'BSA': 68.199, 'YCl3': 62.233333333333334, 'T': 4},
        'composition_id': 'QD-preparation', 'mixing_id': 'QD-mixing',
        'sample_temperature_setpoint_c': 4,
    }
    driver.set_sample('vial-T04', sample_uuid='SAM-T04', **first_measurement)
    driver.data.finalize()
    driver.data.update({'task_name': 'measure'})
    for name, value in first_measurement.items():
        assert driver.get_sample()[name] == value
        assert driver.data[name] == value
    assert driver.data['sample_uuid'] == 'SAM-T04'
    assert driver.data['vial_uuid'] == 'VIAL-1'


def test_sample_updates_and_reset_do_not_change_system_metadata():
    driver = _driver()
    driver.data['driver_name'] = 'SeabreezeUVVis'
    driver.set_sample('first', sample_uuid='SAM-1', composition={'BSA': 50})
    driver.data.finalize()
    driver.set_sample('second', sample_uuid='SAM-2', composition={'BSA': 100})
    driver.data.finalize()
    assert driver.data['composition'] == {'BSA': 100}
    assert driver.data['sample_uuid'] == 'SAM-2'
    driver.reset_sample()
    assert 'composition' not in driver.data
    assert 'sample_uuid' not in driver.data
    assert driver.data['driver_name'] == 'SeabreezeUVVis'


def test_custom_sample_keys_do_not_modify_other_data_packets():
    original = list(DataPacket.PROTECTED_SAMPLE_KEYS)
    driver = _driver()
    driver.set_sample('first', campaign_custom_field=42)
    assert DataPacket.PROTECTED_SAMPLE_KEYS == original
    another_packet = DataTrashcan()
    another_packet['campaign_custom_field'] = 99
    another_packet.reset()
    assert 'campaign_custom_field' not in another_packet


def test_tiled_measurement_contains_first_use_composition_in_dataset_attrs(monkeypatch, tmp_path):
    module = importlib.import_module('AFL.automation.APIServer.data.DataTiled')
    packet = object.__new__(module.DataTiled)
    DataPacket.__init__(packet)
    packet.tiled_client = {'run_documents': Mock()}
    packet.arrays = {}
    packet.backup_path = tmp_path
    write_dataset = Mock()
    monkeypatch.setattr(module, 'write_xarray_dataset', write_dataset)
    driver = _driver(packet)
    composition = {'BSA': 68.199, 'YCl3': 62.233333333333334}
    design_space = {**composition, 'T': 4}
    driver.set_sample('vial-T04', sample_uuid='SAM-T04', AL_campaign_name='campaign',
                      composition=composition, design_space=design_space)
    packet.finalize()
    packet['task_name'] = 'measure'
    packet['main_dataset'] = xr.Dataset({'extinction': ('wavelength', [0.2, 0.3])})
    packet.finalize()
    write_dataset.assert_called_once()
    dataset = write_dataset.call_args.args[1]
    assert dataset.attrs['composition'] == composition
    assert dataset.attrs['design_space'] == design_space
    assert dataset.attrs['sample_uuid'] == 'SAM-T04'
    assert dataset.attrs['AL_campaign_name'] == 'campaign'
