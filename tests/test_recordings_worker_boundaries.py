"""Regression coverage for recording executor and configuration boundaries."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from custom_components.xsense import recordings_io as io
from custom_components.xsense import recordings_media as media


@pytest.mark.asyncio
async def test_ffmpeg_configuration_is_scoped_to_each_worker(monkeypatch):
    main_thread = threading.get_ident()
    hass = SimpleNamespace(data={})
    monkeypatch.setattr(io, "get_ffmpeg_manager", lambda _: SimpleNamespace(binary="/custom/ffmpeg"))

    def inspect_worker():
        assert threading.get_ident() != main_thread
        return io.recording_ffmpeg_binary()

    assert await io.async_recording_job(hass, inspect_worker) == "/custom/ffmpeg"
    assert io.recording_ffmpeg_binary() == "ffmpeg"

    def unavailable(_):
        raise ValueError("ffmpeg component not initialized")

    monkeypatch.setattr(io, "get_ffmpeg_manager", unavailable)
    assert await io.async_recording_job(hass, inspect_worker) == "ffmpeg"


@pytest.mark.asyncio
async def test_browse_batches_path_checks_and_preserves_index(monkeypatch):
    main_thread = threading.get_ident()
    jobs = []

    async def execute(function, *args):
        jobs.append(function)
        return await asyncio.to_thread(function, *args)

    hass = SimpleNamespace(data={}, async_add_executor_job=execute)
    monkeypatch.setattr(media, "_recording_media_sync_enabled", lambda *_: True)

    def ready(clip):
        assert threading.get_ident() != main_thread
        return clip["start"] != 2

    def thumbnail(clip):
        assert threading.get_ident() != main_thread
        return f"/thumb/{clip['start']}"

    monkeypatch.setattr(media, "_hls_ready", ready)
    monkeypatch.setattr(media, "_mp4_ready", lambda _: False)
    monkeypatch.setattr(media, "_clip_cache_path", lambda _: None)
    monkeypatch.setattr(media, "_clip_thumbnail_url", thumbnail)
    source = media.XSenseRecordingsMediaSource(hass)
    clips = [{"start": number} for number in range(1, 5)]
    result = await source._async_browse_clips("entry", clips)
    assert len(jobs) == 1
    assert [clip["start"] for clip in result] == [1, 3, 4]
    assert [clip["_browse_thumbnail_url"] for clip in result] == ["/thumb/1", "/thumb/3", "/thumb/4"]
    assert clips == [{"start": number} for number in range(1, 5)]


def test_recording_options_are_snapshotted_before_worker():
    entry = SimpleNamespace(options={"mode": "retained"}, data={"name": "camera"})
    hass = SimpleNamespace(config_entries=SimpleNamespace(async_get_entry=lambda _: entry))
    snapshot = io.recording_config_snapshot(hass, {"cameras": [{"entry_id": "entry"}]})
    entry.options["mode"] = "temporary"
    assert snapshot.config_entries.async_get_entry("entry").options["mode"] == "retained"


def test_hls_segment_containment_preserves_symlink_checks(tmp_path):
    from custom_components.xsense.http import _resolve_hls_segment_path

    root = tmp_path / "hls"
    root.mkdir()
    outside = tmp_path / "outside.ts"
    outside.write_bytes(b"outside")
    (root / "link.ts").symlink_to(outside)
    with pytest.raises(ValueError):
        _resolve_hls_segment_path(root, "link.ts")
    with pytest.raises(ValueError):
        _resolve_hls_segment_path(root, "../outside.ts")
    assert _resolve_hls_segment_path(root, "segment.ts") == root / "segment.ts"


def test_media_tile_compatibility_gate_can_hide_show_and_hide_again():
    from homeassistant.components.media_source import const

    from custom_components.xsense.const import DOMAIN
    from custom_components.xsense.recordings_media_registry import (
        async_hide_recordings_media_source,
        async_show_recordings_media_source,
    )

    hass = SimpleNamespace(data={})
    if hasattr(const, "DATA_MEDIA_SOURCE_PLATFORMS"):
        platforms = SimpleNamespace(_processed={DOMAIN: object()})
        hass.data[const.DATA_MEDIA_SOURCE_PLATFORMS] = platforms
        async_hide_recordings_media_source(hass)
        assert platforms._processed[DOMAIN] is None
        async_show_recordings_media_source(hass)
        assert DOMAIN not in platforms._processed
        platforms._processed[DOMAIN] = object()
        async_hide_recordings_media_source(hass)
        assert platforms._processed[DOMAIN] is None
    else:
        registry = {DOMAIN: object()}
        hass.data[const.MEDIA_SOURCE_DATA] = registry
        async_hide_recordings_media_source(hass)
        assert DOMAIN not in registry
        async_show_recordings_media_source(hass)
        assert isinstance(registry[DOMAIN], media.XSenseRecordingsMediaSource)
        async_hide_recordings_media_source(hass)
        assert DOMAIN not in registry
