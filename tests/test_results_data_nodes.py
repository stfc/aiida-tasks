"""get_result for stored data nodes: a small descriptor, never a server error."""

from __future__ import annotations

import numpy as np
import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida_feff.data.archive import ExafsArchiveData
from aiida_feff.data.xasdata import XasData
from core_stubs import MakeTask, attach_archive, build_core, close_harness
from fakes import make_tokens
from fastapi.testclient import TestClient
from test_core_series import write_archive

from aiida_tasks.adapters.http import create_app
from aiida_tasks.models import NodeDescriptor, TaskError

AGENT = {"Authorization": "Bearer agent-secret"}
K = np.arange(0.05, 16.0, 0.05)
PLAN_ID = "plan_0123456789ab"


@pytest.fixture
def harness(aiida_profile, tmp_path, monkeypatch):
    made = build_core(tmp_path, monkeypatch, [MakeTask])
    yield made
    close_harness(made)


@pytest.fixture
def archive_file(tmp_path):
    return write_archive(tmp_path / "ensemble_results.h5")


def finished_ensemble(archive_file, *, with_archive: bool = True):
    """A workchain with the task extras, an archive output, and a site XasData made by a
    calcfunction inside it, as the exafs.ensemble.v1 run stores them."""

    def build():
        wc = orm.WorkChainNode()
        wc.base.attributes.set("process_label", "EnsembleExafsWorkChain")
        wc.base.extras.set_many({"task_id": "exafs.ensemble.v1", "plan_id": PLAN_ID, "step": 0})
        wc.store()
        if with_archive:
            attach_archive(wc, archive_file)
        xas = XasData()
        xas.set_chi(K, np.sin(K))
        xas.set_array("chi_k_count", np.full(K.shape, 2.0))
        xas.base.attributes.set("site_index", 1)
        calc = orm.CalcFunctionNode()
        calc.base.links.add_incoming(wc, link_type=LinkType.CALL_CALC, link_label="site")
        calc.store()
        xas.base.links.add_incoming(calc, link_type=LinkType.CREATE, link_label="result")
        xas.store()
        xas.base.links.add_incoming(wc, link_type=LinkType.RETURN, link_label="averaged_xas")
        return wc.uuid, wc.pk, xas.uuid

    return build


def test_xas_descriptor_names_the_producer_and_the_series(harness, archive_file):
    wc_uuid, wc_pk, xas_uuid = harness.run(finished_ensemble(archive_file))
    descriptor = harness.core.get_result(xas_uuid)

    assert isinstance(descriptor, NodeDescriptor)
    assert descriptor.type.endswith("XasData")
    assert descriptor.producer == {
        "uuid": wc_uuid,
        "pk": wc_pk,
        "task_id": "exafs.ensemble.v1",
        "plan_id": PLAN_ID,
        "step": 0,
    }
    assert descriptor.summary["arrays"]["chi_k"] == [len(K)]
    assert descriptor.summary["arrays"]["chi_k_count"] == [len(K)]
    assert descriptor.summary["attributes"]["site_index"] == 1
    assert descriptor.series_url == f"/results/{wc_uuid}/series"
    assert len(descriptor.model_dump_json()) < 2000


def test_xas_of_a_workchain_without_archive_has_no_series(harness, archive_file):
    _, _, xas_uuid = harness.run(finished_ensemble(archive_file, with_archive=False))
    descriptor = harness.core.get_result(xas_uuid)
    assert descriptor.producer["task_id"] == "exafs.ensemble.v1"
    assert descriptor.series_url is None


def test_archive_descriptor_points_at_its_own_series(harness, archive_file):
    uuid = harness.run(lambda: ExafsArchiveData(file=str(archive_file)).store().uuid)
    descriptor = harness.core.get_result(uuid)
    assert descriptor.type.endswith("ExafsArchiveData")
    assert descriptor.summary["is_ensemble"] is True
    assert descriptor.summary["n_frames"] == 3
    assert descriptor.summary["n_sites"] == 2
    assert descriptor.summary["overall_arrays"]["chi"] == [len(K)]
    assert descriptor.series_url == f"/results/{uuid}/series"
    assert descriptor.producer is None


def test_unreadable_archive_is_a_descriptor_not_an_error(harness, tmp_path):
    bogus = tmp_path / "not_hdf5.h5"
    bogus.write_text("this is not an archive")
    uuid = harness.run(lambda: ExafsArchiveData(file=str(bogus)).store().uuid)
    descriptor = harness.core.get_result(uuid)
    assert "error" in descriptor.summary
    assert descriptor.series_url is None


def test_other_data_node_is_a_generic_descriptor(harness):
    uuid = harness.run(lambda: orm.Int(7).store().uuid)
    descriptor = harness.core.get_result(uuid)
    assert descriptor.type == "data.core.int.Int"
    assert descriptor.label == ""
    assert descriptor.producer is None
    assert descriptor.summary == {}
    assert descriptor.series_url is None


def test_non_uuid_is_422(harness):
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_result("not-a-uuid")
    assert excinfo.value.status == 422
    assert excinfo.value.issues[0].code == "invalid_uuid"


def test_unknown_uuid_is_404(harness):
    with pytest.raises(TaskError) as excinfo:
        harness.core.get_result("00000000-0000-0000-0000-000000000000")
    assert excinfo.value.status == 404


@pytest.fixture
def client(harness, tmp_path):
    return TestClient(create_app(harness.core, make_tokens(tmp_path)))


def test_http_returns_descriptors_for_data_nodes(client, harness, archive_file):
    wc_uuid, _, xas_uuid = harness.run(finished_ensemble(archive_file))
    archive_uuid = harness.run(lambda: ExafsArchiveData(file=str(archive_file)).store().uuid)
    generic_uuid = harness.run(lambda: orm.Int(7).store().uuid)

    for uuid in (xas_uuid, archive_uuid, generic_uuid):
        response = client.get(f"/results/{uuid}", headers=AGENT)
        assert response.status_code == 200, response.text
        NodeDescriptor.model_validate(response.json())
    xas = NodeDescriptor.model_validate(client.get(f"/results/{xas_uuid}", headers=AGENT).json())
    assert xas.series_url == f"/results/{wc_uuid}/series"
    assert client.get(f"/results/{wc_uuid}/series", headers=AGENT).status_code == 200


def test_http_status_codes_for_missing_and_malformed_uuids(client):
    missing = client.get("/results/00000000-0000-0000-0000-000000000000", headers=AGENT)
    assert missing.status_code == 404
    assert missing.json()["errors"][0]["code"] == "unknown_node"
    malformed = client.get("/results/not-a-uuid", headers=AGENT)
    assert malformed.status_code == 422
    assert malformed.json()["errors"][0]["code"] == "invalid_uuid"
