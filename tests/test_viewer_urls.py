"""Signed standalone viewer pages: URL signing, the `/ui/*` routes and `view_url` in MCP results."""

from __future__ import annotations

import json
import re
from urllib.parse import parse_qsl, urlsplit

import anyio
import pytest
from fastapi.testclient import TestClient
from mcp import Client
from transport_fakes import (
    DATA_UUID,
    PLAN_ID,
    RESULT_UUID,
    VIEW_NAME,
    FakeApi,
    make_tokens,
)

from aiida_tasks.models import Envelope, StepStatus
from aiida_tasks.service import assemble_app
from aiida_tasks.transports.http import create_app
from aiida_tasks.transports.mcp import build_mcp
from aiida_tasks.transports.mcp_apps import (
    VIEW_URL_TTL_S,
    VIEWER_CSP,
    derive_view_secret,
    inject_standalone_data,
    sign_view_url,
    verify_view_sig,
)

BASE = "http://testserver"
SECRET = derive_view_secret("seed")
NOW = 1_800_000_000
EMBEDDED = re.compile(
    r'<script id="aiida-standalone-data" type="application/json">(.*?)</script>', re.DOTALL
)


def _split(url: str) -> tuple[str, dict[str, str]]:
    parts = urlsplit(url)
    return parts.path, dict(parse_qsl(parts.query))


def _verifies(url: str, secret: bytes = SECRET, now: int | None = None) -> bool:
    path, query = _split(url)
    return verify_view_sig(
        path, secret, exp=query.pop("exp", None), sig=query.pop("sig", None), query=query, now=now
    )


def _embedded(html: str):
    match = EMBEDDED.search(html)
    assert match, "no embedded standalone data"
    return json.loads(match.group(1))


# ---- derive_view_secret, sign_view_url, verify_view_sig ----


def test_the_secret_is_derived_from_its_seed_and_random_without_one():
    assert derive_view_secret("a") == derive_view_secret(b"a")
    assert derive_view_secret("a") != derive_view_secret("b")
    assert len(derive_view_secret("a")) == 32
    assert derive_view_secret(None) != derive_view_secret(None)


def test_a_signed_url_verifies_and_carries_its_expiry():
    url = sign_view_url(BASE + "/", "/ui/plans/p", SECRET, now=NOW)
    path, query = _split(url)
    assert url.startswith(f"{BASE}/ui/plans/p?")
    assert path == "/ui/plans/p"
    assert query["exp"] == str(NOW + VIEW_URL_TTL_S)
    assert len(query["sig"]) == 32
    assert _verifies(url, now=NOW)


def test_a_signed_url_with_query_parameters_keeps_them():
    url = sign_view_url(BASE, "/ui/views/u/v", SECRET, query={"format": "x", "empty": ""}, now=NOW)
    _, query = _split(url)
    assert query["format"] == "x"
    assert "empty" not in query
    assert _verifies(url, now=NOW)


def test_the_signature_does_not_depend_on_query_order():
    path = "/ui/views/u/v"
    one = sign_view_url(BASE, path, SECRET, query={"a": "1", "b": "2"}, now=NOW)
    two = sign_view_url(BASE, path, SECRET, query={"b": "2", "a": "1"}, now=NOW)
    assert _split(one)[1]["sig"] == _split(two)[1]["sig"]


def test_a_tampered_signature_fails():
    path, query = _split(sign_view_url(BASE, "/ui/plans/p", SECRET, now=NOW))
    sig = query["sig"]
    flipped = ("0" if sig[0] != "0" else "1") + sig[1:]
    assert not verify_view_sig(path, SECRET, exp=query["exp"], sig=flipped, now=NOW)
    assert not verify_view_sig(path, SECRET, exp=query["exp"], sig=None, now=NOW)
    assert not verify_view_sig(path, SECRET, exp=None, sig=sig, now=NOW)


def test_a_tampered_query_parameter_path_or_expiry_fails():
    url = sign_view_url(BASE, "/ui/views/u/v", SECRET, query={"site": "1"}, now=NOW)
    path, query = _split(url)
    exp, sig = query.pop("exp"), query.pop("sig")
    assert verify_view_sig(path, SECRET, exp=exp, sig=sig, query=query, now=NOW)
    assert not verify_view_sig(path, SECRET, exp=exp, sig=sig, query={"site": "2"}, now=NOW)
    assert not verify_view_sig(path, SECRET, exp=exp, sig=sig, query={}, now=NOW)
    assert not verify_view_sig(
        path, SECRET, exp=exp, sig=sig, query={**query, "extra": "1"}, now=NOW
    )
    assert not verify_view_sig("/ui/views/u/w", SECRET, exp=exp, sig=sig, query=query, now=NOW)
    assert not verify_view_sig(path, SECRET, exp=str(int(exp) + 1), sig=sig, query=query, now=NOW)
    assert not verify_view_sig(path, SECRET, exp="soon", sig=sig, query=query, now=NOW)


def test_the_wrong_secret_fails():
    url = sign_view_url(BASE, "/ui/plans/p", SECRET, now=NOW)
    assert not _verifies(url, derive_view_secret("other"), now=NOW)


def test_an_expired_url_fails_and_the_expiry_second_still_works():
    url = sign_view_url(BASE, "/ui/plans/p", SECRET, ttl_s=60, now=NOW)
    assert _verifies(url, now=NOW + 60)
    assert not _verifies(url, now=NOW + 61)


# ---- inject_standalone_data ----


def test_injected_data_round_trips_before_the_closing_body_tag():
    html = inject_standalone_data("<html><body><p>x</p></BODY></html>", {"a": [1, "b"]})
    assert _embedded(html) == {"a": [1, "b"]}
    assert html.index("aiida-standalone-data") < html.index("</BODY>")


def test_injected_data_cannot_close_its_script_element():
    payload = {"note": "</script><script>alert(1)</script><!-- <script>"}
    html = inject_standalone_data("<body></body>", payload)
    assert html.count("</script>") == 1
    assert "<!--" not in html
    assert _embedded(html) == payload


def test_injected_data_without_a_body_tag_goes_at_the_end():
    html = inject_standalone_data("<p>x</p>", {"a": 1})
    assert html.startswith("<p>x</p><script")
    assert _embedded(html) == {"a": 1}


# ---- the /ui routes ----


@pytest.fixture
def core():
    return FakeApi()


@pytest.fixture
def client(core, tmp_path):
    return TestClient(create_app(core, make_tokens(tmp_path), view_secret=SECRET))


def _signed(path: str, query: dict[str, str] | None = None, **kwargs) -> str:
    url = sign_view_url(BASE, path, SECRET, query=query, **kwargs)
    return url[len(BASE) :]


def _assert_viewer_headers(response) -> None:
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["content-security-policy"] == VIEWER_CSP
    assert response.headers["cache-control"] == "no-store"


def test_plan_page_shows_the_check_of_the_plan(client, core):
    response = client.get(_signed(f"/ui/plans/{PLAN_ID}"))
    _assert_viewer_headers(response)
    data = _embedded(response.text)
    assert data["plan_id"] == PLAN_ID
    assert "steps" in data
    assert core.calls[-1][0] == "check"


def test_plan_page_with_the_proposal_kind_shows_the_proposal(client, core):
    response = client.get(_signed(f"/ui/plans/{PLAN_ID}", {"kind": "proposal"}))
    _assert_viewer_headers(response)
    assert "approve_url" in _embedded(response.text)
    assert core.calls[-1][0] == "get_proposal"


def test_result_page_shows_the_result(client):
    response = client.get(_signed(f"/ui/results/{RESULT_UUID}"))
    _assert_viewer_headers(response)
    assert _embedded(response.text)["uuid"] == RESULT_UUID
    node = client.get(_signed(f"/ui/results/{DATA_UUID}"))
    assert _embedded(node.text)["uuid"] == DATA_UUID


def test_result_page_merges_structure_view_for_standalone_viewer(tmp_path):
    from aiida_tasks.models import NodeDescriptor, ViewRef

    class _StructureApi(FakeApi):
        def get_result(self, uuid):
            return NodeDescriptor(
                uuid=uuid,
                pk=9,
                type="data.core.structure.StructureData",
                label="",
                summary={"formula": "Au"},
                views=[
                    ViewRef(
                        name="structure", description="3D", url=f"/results/{uuid}/views/structure"
                    )
                ],
            )

        def get_view(self, uuid, name, params=None):
            assert name == "structure"
            return {"view": "structure", "summary": {"formula": "Au"}, "structure": {"sites": []}}

    app = TestClient(create_app(_StructureApi(), make_tokens(tmp_path), view_secret=SECRET))
    response = app.get(_signed(f"/ui/results/{DATA_UUID}"))
    _assert_viewer_headers(response)
    embedded = _embedded(response.text)
    assert embedded["uuid"] == DATA_UUID
    assert embedded["structure"] == {"sites": []}


def test_view_page_passes_the_signed_parameters_to_the_view(client, core):
    path = f"/ui/views/{RESULT_UUID}/{VIEW_NAME}"
    response = client.get(_signed(path, {"k_min": "2", "format": "vega-lite"}))
    _assert_viewer_headers(response)
    data = _embedded(response.text)
    assert data["view"] == VIEW_NAME
    assert core.calls[-1] == (
        "get_view",
        (RESULT_UUID, VIEW_NAME, {"k_min": "2", "format": "vega-lite"}),
        {},
    )
    client.get(_signed(path))
    assert core.calls[-1] == ("get_view", (RESULT_UUID, VIEW_NAME, None), {})


class _ViewApi(FakeApi):
    def get_view(self, uuid, name, params=None):
        if name == "trajectory":
            return {"view": name, "trajectory": {"frames": []}}
        if name == "structure":
            return {"view": name, "summary": {}}
        if name == "huge":
            return {"view": name, "too_large": True}
        if name == "series":
            return {"view": name, "series": [1, 2]}
        return super().get_view(uuid, name, params)


@pytest.mark.parametrize(
    ("name", "viewer", "other"),
    [
        ("trajectory", "matterviz", "vega-embed"),
        ("structure", "matterviz", "vega-embed"),
        ("huge", "matterviz", "vega-embed"),
        ("series", "vega-embed", "matterviz"),
        (VIEW_NAME, "vega-embed", "matterviz"),
    ],
)
def test_view_page_serves_the_viewer_that_renders_the_view(tmp_path, name, viewer, other):
    app = TestClient(create_app(_ViewApi(), make_tokens(tmp_path), view_secret=SECRET))
    response = app.get(_signed(f"/ui/views/{RESULT_UUID}/{name}"))
    _assert_viewer_headers(response)
    assert viewer in response.text
    assert other not in response.text
    assert _embedded(response.text)["view"] == name


@pytest.mark.parametrize(
    "path",
    [
        f"/ui/plans/{PLAN_ID}",
        f"/ui/results/{RESULT_UUID}",
        f"/ui/views/{RESULT_UUID}/{VIEW_NAME}",
    ],
)
def test_a_missing_bad_or_expired_signature_is_refused_without_calling_the_api(client, core, path):
    other = sign_view_url(BASE, path, derive_view_secret("other"))
    refused = [
        client.get(path),
        client.get(f"{path}?exp={NOW}&sig={'0' * 32}"),
        client.get(_signed(path, now=1)),
        client.get(other[len(BASE) :]),
    ]
    for response in refused:
        assert response.status_code == 403
        assert response.json()["errors"][0]["code"] == "invalid_signature"
    assert core.calls == []


def test_a_signature_of_one_page_does_not_open_another(client, core):
    signed = _signed(f"/ui/plans/{PLAN_ID}")
    query = signed.split("?", 1)[1]
    response = client.get(f"/ui/results/{RESULT_UUID}?{query}")
    assert response.status_code == 403
    assert core.calls == []


def test_a_view_parameter_cannot_be_changed_or_added(client, core):
    path = f"/ui/views/{RESULT_UUID}/{VIEW_NAME}"
    signed = _signed(path, {"site": "1"})
    assert client.get(signed.replace("site=1", "site=2")).status_code == 403
    assert client.get(signed + "&frame=3").status_code == 403
    assert core.calls == []


def test_a_signed_page_of_an_unknown_node_is_a_structured_404(client):
    response = client.get(_signed(f"/ui/results/{PLAN_ID}"))
    assert response.status_code == 404
    assert response.json()["errors"][0]["code"] == "unknown_node"


def test_ui_routes_are_absent_without_a_view_secret(tmp_path):
    bare = TestClient(create_app(FakeApi(), make_tokens(tmp_path)))
    assert bare.get(_signed(f"/ui/plans/{PLAN_ID}")).status_code == 404


def test_ui_routes_are_not_in_the_openapi_document(client):
    assert not [path for path in client.get("/openapi.json").json()["paths"] if "/ui/" in path]


def test_the_api_routes_still_need_a_token(client):
    assert client.get(f"/plans/{PLAN_ID}").status_code == 401


# ---- view_url in MCP tool results ----


def _call(backend, tool: str, arguments: dict, **build_kwargs) -> dict:
    async def main():
        async with Client(build_mcp(backend, **build_kwargs)) as client:
            return await client.call_tool(tool, arguments)

    result = anyio.run(main)
    assert not result.is_error
    return result.structured_content


def _build(base: str | None = BASE, secret: bytes | None = SECRET) -> dict:
    return {"approve_base_url": base, "view_secret": secret}


PLAN_ARGS = {
    "investigation": "test-investigation",
    "steps": [{"task_id": "mlip.md.v1", "version": 1, "inputs": {}}],
}
TOOL_CALLS = {
    "propose_run": {"plan": PLAN_ARGS},
    "check": {"plan_id": PLAN_ID},
    "get_proposal": {"plan_id": PLAN_ID},
    "get_result": {"uuid": RESULT_UUID},
    "get_view": {"uuid": RESULT_UUID, "name": VIEW_NAME, "params": {"k_min": 2, "kw": True}},
}


@pytest.mark.parametrize("tool", sorted(TOOL_CALLS))
def test_view_url_is_omitted_without_a_base_url_or_a_secret(tool):
    for build in (_build(secret=None), _build(base=None), {}):
        assert "view_url" not in _call(FakeApi(), tool, TOOL_CALLS[tool], **build)


@pytest.mark.parametrize("tool", sorted(TOOL_CALLS))
def test_view_url_of_a_tool_result_opens_its_page(tool, tmp_path):
    structured = _call(FakeApi(), tool, TOOL_CALLS[tool], approval_mode="url", **_build())
    url = structured["view_url"]
    assert url.startswith(BASE + "/ui/")
    app = TestClient(create_app(FakeApi(), make_tokens(tmp_path), view_secret=SECRET))
    response = app.get(url)
    _assert_viewer_headers(response)
    assert "aiida-standalone-data" in response.text


def test_the_view_url_of_each_tool_names_its_page():
    def link(tool: str) -> tuple[str, dict[str, str]]:
        return _split(_call(FakeApi(), tool, TOOL_CALLS[tool], **_build())["view_url"])

    assert link("propose_run")[0] == f"/ui/plans/{PLAN_ID}"
    assert link("check")[0] == f"/ui/plans/{PLAN_ID}"
    assert "kind" not in link("check")[1]
    assert link("get_proposal")[1]["kind"] == "proposal"
    assert link("get_result")[0] == f"/ui/results/{RESULT_UUID}"
    path, query = link("get_view")
    assert path == f"/ui/views/{RESULT_UUID}/{VIEW_NAME}"
    assert (query["k_min"], query["kw"]) == ("2", "true")


def test_the_view_url_of_a_view_with_a_nested_parameter_is_omitted():
    arguments = {"uuid": RESULT_UUID, "name": VIEW_NAME, "params": {"sites": [1, 2]}}
    assert "view_url" not in _call(FakeApi(), "get_view", arguments, **_build())


class _ChainApi(FakeApi):
    """A finished step whose envelope has one output node and one view."""

    def _envelope(self, uuid: str) -> Envelope:
        return super().get_result(RESULT_UUID).model_copy(
            update={"uuid": uuid, "outputs": {"traj_output": DATA_UUID}}
        )

    def check(self, plan_id: str):
        checked = super().check(plan_id)
        step = StepStatus(
            index=0,
            task_id="mlip.md.v1",
            state="finished",
            process_uuid=RESULT_UUID,
            structure_uuid=DATA_UUID,
            envelope=self._envelope(RESULT_UUID),
        )
        return checked.model_copy(update={"steps": [step]})

    def get_result(self, uuid: str):
        return self._envelope(uuid) if uuid == RESULT_UUID else super().get_result(uuid)


def _opens(url: str, uuid: str) -> bool:
    return _split(url)[0] == f"/ui/results/{uuid}" and _verifies(url)


def test_get_result_links_its_views_and_output_nodes():
    result = _call(_ChainApi(), "get_result", TOOL_CALLS["get_result"], **_build())

    assert _opens(result["view_url"], RESULT_UUID)
    assert _opens(result["output_view_urls"]["traj_output"], DATA_UUID)
    view_path, _ = _split(result["views"][0]["view_url"])
    assert view_path == f"/ui/views/{RESULT_UUID}/{VIEW_NAME}"
    assert _verifies(result["views"][0]["view_url"])


def test_check_links_each_step_and_its_envelope():
    step = _call(_ChainApi(), "check", TOOL_CALLS["check"], **_build())["steps"][0]

    assert _opens(step["view_url"], RESULT_UUID)
    assert _opens(step["structure_view_url"], DATA_UUID)
    assert _opens(step["envelope"]["view_url"], RESULT_UUID)
    assert _opens(step["envelope"]["output_view_urls"]["traj_output"], DATA_UUID)


def test_node_links_are_omitted_without_a_secret():
    result = _call(_ChainApi(), "get_result", TOOL_CALLS["get_result"], **_build(secret=None))
    step = _call(_ChainApi(), "check", TOOL_CALLS["check"], **_build(secret=None))["steps"][0]

    assert "output_view_urls" not in result and "view_url" not in result["views"][0]
    assert "view_url" not in step and "structure_view_url" not in step
    assert "view_url" not in step["envelope"]


def test_the_view_url_leaves_the_rest_of_the_result_unchanged():
    plain = _call(FakeApi(), "check", TOOL_CALLS["check"])
    linked = _call(FakeApi(), "check", TOOL_CALLS["check"], **_build())
    assert {k: v for k, v in linked.items() if k != "view_url"} == plain


def test_the_assembled_service_serves_the_links_derived_from_its_agent_token(tmp_path):
    tokens = make_tokens(tmp_path)
    secret = derive_view_secret(tokens.agent)
    structured = _call(FakeApi(), "check", TOOL_CALLS["check"], **_build(secret=secret))
    app = assemble_app(FakeApi(), tokens, approve_base_url=BASE)
    assert TestClient(app).get(structured["view_url"]).status_code == 200
    stale = _call(FakeApi(), "check", TOOL_CALLS["check"], **_build())
    assert TestClient(app).get(stale["view_url"]).status_code == 403
