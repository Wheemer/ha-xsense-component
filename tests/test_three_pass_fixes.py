"""Regressions for the eleven server audit findings."""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator
from test_audit_repairs import make_coordinator, make_station
from test_webrtc_signal import FakeWebSocket, b64_json, ticket

from custom_components.xsense import repairs
from custom_components.xsense.python_xsense.async_xsense import AsyncXSense
from custom_components.xsense.python_xsense.device import Device
from custom_components.xsense.python_xsense.exceptions import APIFailure
from custom_components.xsense.python_xsense.webrtc_signal import (
    XSenseWebRTCSignalSession,
    aiohttp,
    parse_signal_message,
)


@pytest.mark.parametrize("raw", ["[]", "null", "1", '"text"', '{"messageType":["SDP_ANSWER"]}', '{"event":{}}'])
async def test_invalid_signal_frame_does_not_hide_following_answer(raw, monkeypatch):
    assert parse_signal_message(raw)[0] is None
    signal = XSenseWebRTCSignalSession(
        session=object(), ticket=ticket(), offer_sdp="v=0\r\n",
        resolution="1920x1080", camera_online=True,
    )
    valid = {"messageType": "SDP_ANSWER", "messagePayload": {
        "senderClientId": "SSC0ATEST", "recipientClientId": "client123",
        "messagePayload": b64_json({"type": "answer", "sdp": "v=0\r\n"}),
    }}

    class Socket(FakeWebSocket):
        close_code = 1000

        async def __aiter__(self):
            for frame in (raw, json.dumps(valid)):
                yield NS(type=aiohttp.WSMsgType.TEXT, data=frame)

    signal._ws = Socket()
    monkeypatch.setattr(signal, "_schedule_signal_reconnect", Mock())
    await signal._read_loop()
    assert await signal._answer == "v=0\r\n"


def camera(serial="camera"):
    result = NS(sn=serial, type="SSC0A", data={})
    result.set_data = result.data.update
    return result


@pytest.mark.parametrize("kind", ["audio", "ai"])
async def test_camera_bundle_writes_preserve_concurrent_changes(kind):
    client, cam = AsyncXSense(), camera()
    cam.data.update(liveAudioToggleOn=False, recordingAudioToggleOn=False)
    first_started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def send(_camera, endpoint, **payload):
        calls.append(payload)
        if len(calls) == 1:
            first_started.set()
            await release.wait()

    client._camera_addx_call = send
    if kind == "audio":
        first_call = client.update_camera_audio(cam, liveAudioToggleOn=True)
        second_call = lambda: client.update_camera_audio(cam, recordingAudioToggleOn=True)
    else:
        first_call = client.update_camera_ai_notification(cam, "person", True)
        second_call = lambda: client.update_camera_ai_notification(cam, "pet", True)
    first = asyncio.create_task(first_call)
    await asyncio.wait_for(first_started.wait(), 1)
    second = asyncio.create_task(second_call())
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(first, second)
    assert len(calls) == 2
    if kind == "audio":
        assert calls[-1]["deviceAudio"]["liveAudioToggleOn"] is True
        assert calls[-1]["deviceAudio"]["recordingAudioToggleOn"] is True
    else:
        assert {"person", "pet"} <= calls[-1]["eventObjectType"].keys()
        assert cam.data["aiNotificationPerson"] is True
        assert cam.data["aiNotificationPet"] is True


async def test_camera_bundle_lock_releases_on_error_and_does_not_block_other_camera():
    client, one, two = AsyncXSense(), camera("one"), camera("two")
    entered, release, other = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def send(cam, endpoint, **payload):
        if cam is one:
            entered.set()
            await release.wait()
            raise APIFailure("offline")
        other.set()

    client._camera_addx_call = send
    task = asyncio.create_task(client.update_camera_audio(one, liveAudioToggleOn=True))
    await entered.wait()
    await asyncio.wait_for(client.update_camera_audio(two, liveAudioToggleOn=True), 1)
    assert other.is_set()
    release.set()
    with pytest.raises(APIFailure):
        await task
    assert not one.data
    client._camera_addx_call = AsyncMock()
    await asyncio.wait_for(client.update_camera_audio(one, liveAudioToggleOn=True), 1)
    assert one.data["liveAudioToggleOn"] is True


async def test_cancelled_camera_bundle_write_releases_lock_without_updating_cache():
    client, cam = AsyncXSense(), camera()
    entered = asyncio.Event()

    async def wait(*args, **kwargs):
        entered.set()
        await asyncio.Future()

    client._camera_addx_call = wait
    task = asyncio.create_task(client.update_camera_audio(cam, liveAudioToggleOn=True))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not cam.data
    client._camera_addx_call = AsyncMock()
    await asyncio.wait_for(client.update_camera_audio(cam, recordingAudioToggleOn=True), 1)
    assert cam.data == {"recordingAudioToggleOn": True}


@pytest.mark.parametrize("reader", ["get_house", "get_thing"])
async def test_shadow_response_status_is_task_local(reader):
    client = AsyncXSense()
    client._aws_token_expiring = lambda: False
    client._thing_request = client._house_request = lambda target, page: (page, {})
    started, release = asyncio.Event(), asyncio.Event()

    class Response:
        def __init__(self, status):
            self.status = status

        async def json(self):
            if self.status == 404:
                started.set()
                await release.wait()
            return {"actual_status": self.status}

    @asynccontextmanager
    async def request(method, url, **kwargs):
        yield Response(404 if url == "missing" else 200)

    client._shadow_request = request

    async def read():
        result = await getattr(client, reader)(NS(), "missing")
        return result, client._lastres.status

    pending = asyncio.create_task(read())
    await started.wait()
    await getattr(client, reader)(NS(), "present")
    release.set()
    result, status = await pending
    assert result == {"actual_status": 404}
    assert status == 404
    assert client._lastres.status == 200


@pytest.mark.parametrize("method", ["addx_call", "ipc_call", "ai_service_call"])
@pytest.mark.parametrize("value", [[], None, "text", 1, ValueError("invalid JSON")])
async def test_camera_http_wrappers_reject_invalid_response_shapes(method, value):
    client = AsyncXSense()
    client._access_token_expiring = lambda: False
    client._get_addx_session = AsyncMock(return_value={
        "nodeType": next(iter(client.ADDX_API_BY_NODE)), "token": "offline",
    })
    client._addx_body = lambda session, data: data
    client._signed_body = lambda data, code, **kwargs: data

    class Response:
        status = 200

        async def json(self):
            if isinstance(value, Exception):
                raise value
            return value

    class Session:
        @asynccontextmanager
        async def post(self, *args, **kwargs):
            yield Response()

    client._get_session = AsyncMock(return_value=Session())
    with pytest.raises(APIFailure):
        await getattr(client, method)("offline")


@pytest.mark.parametrize("failure", ["fsync", "replace"])
def test_failed_blueprint_replacement_preserves_original(tmp_path, monkeypatch, failure):
    path = tmp_path / "camera.yaml"
    path.write_text("original", encoding="utf-8")
    monkeypatch.setattr(repairs, "_stale_camera_blueprint_paths", lambda *args: [path])

    def fail(*args, **kwargs):
        raise OSError("injected interrupted write")

    monkeypatch.setattr(os, failure, fail)
    result = repairs._update_stale_camera_blueprints(tmp_path, "replacement")
    assert result["failed"] == ["camera.yaml"]
    assert path.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("phase", ["publish", "confirmation"])
async def test_shutdown_joins_setting_confirmation_waits(paired, phase, monkeypatch):
    station = make_station(category="SBS50" if paired else "SBS0A")
    station.house.house_id = "house"
    c = make_coordinator(station)
    c._sbs0a_pending_settings, c._pending_paired_schedules = set(), set()
    removed = Mock()
    mqtt = NS(connected=True, async_subscribe=AsyncMock(return_value=removed),
              async_disconnect=AsyncMock(), on_data=None)
    c.mqtt_servers = {"test": mqtt}
    async def submit(*args):
        if phase == "publish":
            await asyncio.Future()
        return "request"

    c.xsense.do_thing, c.xsense.close = AsyncMock(side_effect=submit), AsyncMock()
    c.xsense.request_paired_night_schedule = AsyncMock(side_effect=submit)
    device = NS(station=station, entity_id="child")
    task = asyncio.create_task(c.async_set_paired_night_schedule(device, True, "UTC", {})
        if paired else c.async_set_sbs0a_setting(station, "voiceVol", 50))
    submitted = c.xsense.request_paired_night_schedule if paired else c.xsense.do_thing
    async with asyncio.timeout(1):
        while not submitted.await_count:
            await asyncio.sleep(0)
    monkeypatch.setattr(DataUpdateCoordinator, "async_shutdown", AsyncMock())
    await asyncio.wait_for(c.async_shutdown(), 1)
    try:
        assert task.done()
        assert task.cancelled()
        assert not c._operation_tasks
        assert not c._pending_paired_schedules
        assert not c._sbs0a_pending_settings
        removed.assert_called_once()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("model", ["SC01-MR", "XP0H-MR", "XP0P-MR"])
@pytest.mark.parametrize("edition", [0, 9])
async def test_legacy_combo_mute_follows_current_direct_apk_caller(model, edition):
    station = make_station()
    device = Device(station, deviceType=model, deviceId="child", deviceSn="12345678")
    device.set_data({"smokeEdition": edition})
    client = AsyncXSense()
    client.do_thing = AsyncMock()
    await client.action(device, "mute")
    args = client.do_thing.call_args.args
    assert args[1] == "2nd_appmute"
    assert args[2]["state"]["desired"]["shadow"] == "appSc07mrMute"


@pytest.mark.parametrize("method", ["create_light_schedule", "update_light_schedule", "create_mailbox_schedule", "update_mailbox_schedule"])
@pytest.mark.parametrize("valid", [None, False, True])
async def test_schedule_timezone_mode_matches_station_capability(method, valid):
    station = make_station()
    if valid is not None:
        station.data.update(timeZoneValid=valid, zoneName="Europe/Berlin")
    device = Device(station, deviceType="SMA0A", deviceId="child", deviceSn="12345678")
    client = AsyncXSense()
    client.api_call = AsyncMock()
    args = {"start_time": "2100", "end_time": "0700", "week_days": ["1"], "enabled": True, "time_zone": "UTC"}
    if method.startswith("create"):
        args["name"] = "night"
    else:
        args["schedule_id"] = "schedule"
    await getattr(client, method)(device, **args)
    payload = client.api_call.call_args.kwargs
    assert (payload.get("newTimeZoneMode") == "1") is (valid is True)
    assert payload["timeZone"] == ("Europe/Berlin" if valid is True else "UTC")


async def test_sd_format_query_requires_server_queue_identity():
    client, cam = AsyncXSense(), camera()
    client._camera_addx_call = AsyncMock(return_value={})
    await client.query_camera_sd_card_format(cam, queue_id="format-job-123")
    assert client._camera_addx_call.call_args.kwargs["queueId"] == "format-job-123"
    with pytest.raises(ValueError):
        await client.query_camera_sd_card_format(cam, queue_id="")
    assert client._camera_addx_call.await_count == 1


def test_active_support_and_blueprint_sources_use_fork():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "custom_components/xsense/manifest.json").read_text())
    assert manifest["documentation"] == "https://github.com/Wheemer/ha-xsense"
    assert manifest["issue_tracker"] == "https://github.com/Wheemer/ha-xsense/issues"
    assert "https://github.com/Wheemer/ha-xsense/security/advisories/new" in (root / "SECURITY.md").read_text()
    assert repairs.CAMERA_BLUEPRINT_REMOTE_URL.startswith("https://raw.githubusercontent.com/Wheemer/ha-xsense/main/")
    for path in [*root.glob("blueprints/automation/xsense/*.yaml"), *root.glob("custom_components/xsense/blueprints/*.yaml")]:
        assert "source_url: https://github.com/Wheemer/ha-xsense/blob/main/" in path.read_text()
    for path in root.glob("readme/README_*.md"):
        text = path.read_text()
        assert "https://github.com/Jarnsen/ha-xsense-component_test`" not in text
        assert "github.com%2FJarnsen%2Fha-xsense-component_test" not in text


def test_existing_upstream_blueprint_migrates_without_losing_detection(tmp_path):
    current = repairs._bundled_camera_blueprint_path().read_text(encoding="utf-8")
    old = current.replace("Wheemer/ha-xsense", "Jarnsen/ha-xsense-component_test")
    path = tmp_path / "imported.yaml"
    path.write_text(old, encoding="utf-8")
    assert repairs._is_stale_camera_blueprint(old)
    assert not repairs._is_stale_camera_blueprint(current)
    result = repairs._update_stale_camera_blueprints(tmp_path, current)
    assert result == {"updated": ["imported.yaml"], "failed": []}
    assert path.read_text(encoding="utf-8") == current


def test_atomic_blueprint_replacement_preserves_permissions(tmp_path):
    path = tmp_path / "camera.yaml"
    path.write_text("original", encoding="utf-8")
    path.chmod(0o640)
    repairs._atomic_write_blueprint(path, "replacement")
    assert path.read_text(encoding="utf-8") == "replacement"
    assert path.stat().st_mode & 0o777 == 0o640
    assert list(tmp_path.iterdir()) == [path]


def test_source_migration_does_not_downgrade_newer_imported_blueprint(tmp_path):
    current = repairs._bundled_camera_blueprint_path().read_text(encoding="utf-8")
    future = current.replace(
        f"xsense_blueprint_version: {repairs.CAMERA_BLUEPRINT_VERSION}",
        f"xsense_blueprint_version: {repairs.CAMERA_BLUEPRINT_VERSION + 1}",
    ).replace("Wheemer/ha-xsense", "Jarnsen/ha-xsense-component_test")
    path = tmp_path / "future.yaml"
    path.write_text(future, encoding="utf-8")
    result = repairs._update_stale_camera_blueprints(tmp_path, current)
    assert result == {"updated": [], "failed": []}
    assert path.read_text(encoding="utf-8") == future
