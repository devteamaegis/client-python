"""Regression tests for streaming connection leak on error status codes.

Previously, when a streaming response arrived with an error status code
(e.g. 429, 500), the httpx response object was never closed before raising
or before sleeping in a retry loop. Under a shared httpx.Client / AsyncClient
this exhausts the connection pool, causing httpx.PoolTimeout on the next
request even though the underlying connection is idle.

Covered paths
-------------
1. ``basesdk.do_request``        – sync, stream=True, error status code
2. ``basesdk.do_request_async``  – async, stream=True, error status code
3. ``retries.retry_with_backoff`` – streaming TemporaryError closed before sleep
4. ``retries.retry_with_backoff_async`` – async variant
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from mistralai.client.utils.retries import (
    Retries,
    RetryConfig,
    BackoffStrategy,
    TemporaryError,
    retry_with_backoff,
    retry_with_backoff_async,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_streaming_response(status_code: int) -> MagicMock:
    res = MagicMock(spec=httpx.Response)
    res.status_code = status_code
    res.headers = {}
    res.is_stream_consumed = False
    res.close = MagicMock()
    res.aclose = AsyncMock()
    return res


# ---------------------------------------------------------------------------
# retries.py — retry_with_backoff (sync)
# ---------------------------------------------------------------------------

def test_retry_with_backoff_closes_streaming_response_before_sleep():
    """TemporaryError.response.close() must be called before time.sleep."""
    res = _make_streaming_response(429)
    calls: list[str] = []

    def close_side_effect():
        calls.append("close")

    res.close.side_effect = close_side_effect

    attempt = [0]

    def flaky():
        attempt[0] += 1
        if attempt[0] == 1:
            raise TemporaryError(res)
        # Second attempt: succeed
        ok = _make_streaming_response(200)
        return ok

    with patch("time.sleep") as mock_sleep:
        mock_sleep.side_effect = lambda _: calls.append("sleep")
        retry_with_backoff(flaky, initial_interval=1, max_interval=10, exponent=1.5, max_elapsed_time=3600000)

    # close must precede sleep
    assert "close" in calls
    assert "sleep" in calls
    assert calls.index("close") < calls.index("sleep"), (
        "Response was not closed before sleeping: order was " + str(calls)
    )


# ---------------------------------------------------------------------------
# retries.py — retry_with_backoff_async
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_retry_with_backoff_async_closes_streaming_response_before_sleep():
    """TemporaryError.response.aclose() must be awaited before asyncio.sleep."""
    res = _make_streaming_response(429)
    calls: list[str] = []

    async def aclose_side_effect():
        calls.append("aclose")

    res.aclose.side_effect = aclose_side_effect

    attempt = [0]

    async def flaky():
        attempt[0] += 1
        if attempt[0] == 1:
            raise TemporaryError(res)
        return _make_streaming_response(200)

    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        async def sleep_side_effect(_):
            calls.append("sleep")

        mock_sleep.side_effect = sleep_side_effect
        await retry_with_backoff_async(
            flaky, initial_interval=1, max_interval=10, exponent=1.5, max_elapsed_time=3600000
        )

    assert "aclose" in calls
    assert "sleep" in calls
    assert calls.index("aclose") < calls.index("sleep"), (
        "Response was not closed before sleeping: order was " + str(calls)
    )


# ---------------------------------------------------------------------------
# basesdk.do_request (sync) — stream=True + error status code
# ---------------------------------------------------------------------------

def test_do_request_closes_stream_on_error_status():
    """do_request must call http_res.close() before raising on error status."""
    from mistralai.client.basesdk import BaseSDK

    res = _make_streaming_response(500)

    # Minimal SDK config stub
    sdk_config = MagicMock()
    sdk_config.debug_logger = MagicMock()
    sdk_config.debug_logger.debug = MagicMock()

    hook_ctx = MagicMock()
    hooks = MagicMock()
    hooks.before_request.return_value = MagicMock(
        method="GET",
        url="https://api.mistral.ai/v1/chat/completions",
        headers={},
        extensions={},
    )
    hooks.after_error.return_value = (None, None)  # no override, no error
    sdk_config.__dict__["_hooks"] = hooks

    client_mock = MagicMock()
    client_mock.send.return_value = res
    sdk_config.client = client_mock

    sdk = BaseSDK.__new__(BaseSDK)
    sdk.sdk_configuration = sdk_config

    from mistralai.client import errors, utils

    with patch.object(utils, "match_status_codes", return_value=True):
        with pytest.raises(errors.SDKError):
            sdk.do_request(
                hook_ctx=hook_ctx,
                request=MagicMock(extensions={}),
                error_status_codes=["5XX"],
                stream=True,
            )

    res.close.assert_called_once()


# ---------------------------------------------------------------------------
# basesdk.do_request_async — stream=True + error status code
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_do_request_async_closes_stream_on_error_status():
    """do_request_async must await http_res.aclose() before raising on error status."""
    from mistralai.client.basesdk import BaseSDK

    res = _make_streaming_response(500)

    sdk_config = MagicMock()
    sdk_config.debug_logger = MagicMock()
    sdk_config.debug_logger.debug = MagicMock()

    hook_ctx = MagicMock()
    hooks = MagicMock()

    before_req_result = MagicMock(
        method="GET",
        url="https://api.mistral.ai/v1/chat/completions",
        headers={},
        extensions={},
    )
    hooks.before_request.return_value = before_req_result
    hooks.after_error.return_value = (None, None)
    sdk_config.__dict__["_hooks"] = hooks

    async_client_mock = AsyncMock()
    async_client_mock.send.return_value = res
    sdk_config.async_client = async_client_mock

    sdk = BaseSDK.__new__(BaseSDK)
    sdk.sdk_configuration = sdk_config

    from mistralai.client import errors, utils
    from mistralai.client.utils import run_sync_in_thread

    async def fake_run_sync(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    with (
        patch.object(utils, "match_status_codes", return_value=True),
        patch("mistralai.client.basesdk.run_sync_in_thread", side_effect=fake_run_sync),
    ):
        with pytest.raises(errors.SDKError):
            await sdk.do_request_async(
                hook_ctx=hook_ctx,
                request=MagicMock(extensions={}),
                error_status_codes=["5XX"],
                stream=True,
            )

    res.aclose.assert_called_once()
