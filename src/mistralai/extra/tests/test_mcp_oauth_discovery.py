"""Tests for MCP OAuth discovery on SSE servers."""

import json
import unittest
from typing import Any
from unittest import mock

import httpx2 as httpx

from mistralai.extra.mcp.auth import build_oauth_params, get_oauth_server_metadata
from mistralai.extra.mcp.sse import MCPClientSSE, SSEServerParams


def _no_well_known_metadata() -> Any:
    return mock.patch(
        "mistralai.extra.mcp.auth.get_well_known_authorization_server_metadata",
        mock.AsyncMock(return_value=None),
    )


class TestOAuthFallbackMetadata(unittest.IsolatedAsyncioTestCase):
    async def test_fallback_metadata_has_registration_endpoint(self) -> None:
        with _no_well_known_metadata():
            metadata = await get_oauth_server_metadata("https://mcp.example")

        self.assertEqual(metadata.registration_endpoint, "https://mcp.example/register")

    async def test_build_oauth_params_registers_at_fallback_endpoint(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                201, json={"client_id": "cid", "client_secret": "csecret"}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with _no_well_known_metadata():
                params = await build_oauth_params(
                    "https://mcp.example",
                    redirect_url="http://localhost/callback",
                    async_client=client,
                )

        self.assertEqual(len(requests), 1)
        self.assertEqual(str(requests[0].url), "https://mcp.example/register")
        self.assertEqual(
            json.loads(requests[0].content)["redirect_uris"],
            ["http://localhost/callback"],
        )
        self.assertEqual((params.client_id, params.client_secret), ("cid", "csecret"))
        self.assertEqual(
            params.scheme.authorization_url, "https://mcp.example/authorize"
        )


class TestMCPClientSSEBaseUrl(unittest.TestCase):
    def test_base_url_removes_only_the_sse_suffix(self) -> None:
        cases = {
            "https://mcp.example/sse": "https://mcp.example",
            "https://mcp.example/sse/": "https://mcp.example",
            "https://mcp.example.services/sse": "https://mcp.example.services",
            "https://example.com/api/messages/sse": "https://example.com/api/messages",
            "https://example.com/mcp/events": "https://example.com/mcp/events",
            "https://example.com/mcp/": "https://example.com/mcp",
        }
        for url, expected in cases.items():
            with self.subTest(url=url):
                client = MCPClientSSE(sse_params=SSEServerParams(url=url))
                self.assertEqual(client.base_url, expected)


if __name__ == "__main__":
    unittest.main()
