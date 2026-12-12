"""Owned cloud MQTT primitives retain matching and cleanup semantics."""

import asyncio

import pytest

from custom_components.xsense.mqtt_support import (
    EnsureJobAfterCooldown,
    matcher_for_topic,
)


def test_wildcards_respect_system_topics():
    assert matcher_for_topic("station/+/state")("station/one/state")
    assert not matcher_for_topic("station/+/state")("station/one/other")
    assert not matcher_for_topic("#")("$aws/things/one/shadow/update")
    assert matcher_for_topic("$aws/things/+/shadow/#")("$aws/things/one/shadow/update")


@pytest.mark.asyncio
async def test_cooldown_coalesces_followup_while_job_is_running():
    started = asyncio.Event()
    release = asyncio.Event()
    second = asyncio.Event()
    calls = 0

    async def job():
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
        else:
            second.set()

    cooldown = EnsureJobAfterCooldown(0, job)
    cooldown.async_schedule()
    await asyncio.wait_for(started.wait(), 1)
    cooldown.async_schedule()
    cooldown.async_schedule()
    release.set()
    await asyncio.wait_for(second.wait(), 1)
    await cooldown.async_cleanup()
    assert calls == 2
    assert cooldown._timer is None
    assert cooldown._task is None


@pytest.mark.asyncio
async def test_cooldown_cleanup_cancels_pending_timer():
    calls = []

    async def job():
        calls.append(True)

    cooldown = EnsureJobAfterCooldown(10, job)
    cooldown.async_schedule()
    await cooldown.async_cleanup()
    await asyncio.sleep(0)
    assert calls == []
    assert cooldown._timer is None
