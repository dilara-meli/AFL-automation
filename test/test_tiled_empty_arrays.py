import importlib
import logging
from types import SimpleNamespace

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("tiled.client")

from AFL.automation.APIServer.DriverWebAppsMixin import DriverWebAppsMixin
from AFL.automation.APIServer.data.DataTiled import DataTiled
from AFL.automation.shared.tiled import prepare_tiled_dataset


@pytest.fixture
def prediction():
    dataset = xr.Dataset(
        {
            "composition_next": (("next_n", "component"), [[1.0, 2.0]]),
            "temperature_next": ("temperature_n", [4.0, 20.0]),
            "T_sampled": (("T_s", "T_d"), np.empty((0, 1))),
            "utility_scalar": 0.5,
        },
        coords={"T_s": np.empty(0, dtype=np.int64)},
        attrs={"campaign": "test-campaign", "nested": {"tags": ["prediction"]}},
    )
    dataset["T_sampled"].attrs["description"] = "Previously measured temperatures"
    return dataset


def test_upload_copy_preserves_results_and_describes_empty_coordinates(prediction):
    original = prediction.copy(deep=True)
    upload = prepare_tiled_dataset(prediction)

    assert set(upload.data_vars) == {
        "composition_next", "temperature_next", "utility_scalar"
    }
    assert "T_s" not in upload.coords
    xr.testing.assert_identical(upload["temperature_next"], original["temperature_next"])
    assert upload["utility_scalar"].item() == 0.5
    declarations = upload.attrs["afl_omitted_empty_variables"]
    assert declarations["T_sampled"] == {
        "dims": ["T_s", "T_d"], "shape": [0, 1], "dtype": "float64",
        "coordinate": False,
        "attrs": {"description": "Previously measured temperatures"},
    }
    assert declarations["T_s"]["coordinate"] is True
    upload.attrs["nested"]["tags"].append("archived")
    xr.testing.assert_identical(prediction, original)
    xr.testing.assert_identical(prepare_tiled_dataset(upload), upload)


def test_nonempty_dataset_keeps_all_variables_without_empty_metadata():
    dataset = xr.Dataset({"signal": ("sample", [1.0, 2.0]), "scalar": 0.0})
    upload = prepare_tiled_dataset(dataset)
    xr.testing.assert_identical(upload, dataset)
    assert "afl_omitted_empty_variables" not in upload.attrs


def _capture_nonempty_upload(captured):
    def write(client, dataset, key=None):
        # Model the backend's rejection, including zero-length coordinates.
        assert all(variable.size > 0 for variable in dataset.variables.values())
        captured["dataset"] = dataset
        captured["key"] = key
        return SimpleNamespace(item={"id": key or "prediction-id"})
    return write


def test_direct_upload_omits_empty_arrays_and_reports_stored_summary(monkeypatch, prediction):
    class UploadDriver(DriverWebAppsMixin):
        def _get_tiled_client(self):
            return object()

        def _get_tiled_run_documents_container(self, create=False):
            return object()

    driver = UploadDriver()
    driver.app = SimpleNamespace(logger=logging.getLogger("test-tiled-upload"))
    captured = {}
    monkeypatch.setattr("tiled.client.xarray.write_xarray_dataset", _capture_nonempty_upload(captured))
    original = prediction.copy(deep=True)

    result = driver.tiled_upload_dataset(dataset=prediction)

    assert result["status"] == "success"
    assert "T_sampled" not in result["dataset_summary"]["data_vars"]
    assert "T_s" not in result["dataset_summary"]["dims"]
    assert captured["dataset"].attrs["afl_omitted_empty_variables"]["T_sampled"]["shape"] == [0, 1]
    xr.testing.assert_identical(prediction, original)


@pytest.mark.parametrize("payload", ["main_dataset", "main_array"])
def test_queue_upload_succeeds_for_empty_dataset_or_array(monkeypatch, tmp_path, prediction, payload):
    module = importlib.import_module("AFL.automation.APIServer.data.DataTiled")
    captured = {}
    monkeypatch.setattr(module, "write_xarray_dataset", _capture_nonempty_upload(captured))
    monkeypatch.setattr("tiled.client.from_uri", lambda *args, **kwargs: object())
    packet = DataTiled("https://tiled.example", "test-key", str(tmp_path))
    monkeypatch.setattr(packet, "_get_or_create_container", lambda name: object())
    packet["uuid"] = "prediction-id"
    packet[payload] = prediction if payload == "main_dataset" else np.empty((0, 1))
    original = prediction.copy(deep=True)

    packet.finalize()

    assert packet.last_tiled_entry_id == "prediction-id"
    assert packet.last_tiled_error is None
    assert captured["key"] == "prediction-id"
    empty_name = "T_sampled" if payload == "main_dataset" else "main_array"
    assert captured["dataset"].attrs["afl_omitted_empty_variables"][empty_name]["shape"] == [0, 1]
    assert not list(tmp_path.glob("*.json"))
    xr.testing.assert_identical(prediction, original)
