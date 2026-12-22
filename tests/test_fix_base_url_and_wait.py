"""Regression tests for fix_base_url and wait/async_wait timeout.

Covers:
  - fix_base_url: only strip a trailing /v1 path; don't mangle /v1beta or proxy URLs
    (issue #855)
  - wait/async_wait: sleep for min(interval, remaining) so timeout fires on time
    (issue #853)
"""

import asyncio
import time
import unittest
from unittest.mock import MagicMock, patch

import pytest

from cohere.client import fix_base_url


class TestFixBaseUrl(unittest.TestCase):
    # --- existing behaviour that must be preserved ---

    def test_v1_suffix_stripped_for_cohere_com(self):
        self.assertEqual(
            fix_base_url("https://api.cohere.com/v1"),
            "https://api.cohere.com",
        )

    def test_v1_suffix_stripped_for_cohere_ai(self):
        self.assertEqual(
            fix_base_url("https://api.cohere.ai/v1"),
            "https://api.cohere.ai",
        )

    def test_v1_suffix_with_trailing_slash_stripped(self):
        """https://api.cohere.com/v1/ was stripped to .../ by the old replace(); keep that."""
        self.assertEqual(
            fix_base_url("https://api.cohere.com/v1/"),
            "https://api.cohere.com/",
        )

    def test_non_cohere_url_unchanged(self):
        url = "https://my-proxy.example.com/v1"
        self.assertEqual(fix_base_url(url), url)

    def test_none_returns_none(self):
        self.assertIsNone(fix_base_url(None))

    # --- regression cases from issue #855 ---

    def test_v1beta_not_mangled(self):
        """fix_base_url must not strip /v1 from inside /v1beta.

        Before fix: replace("/v1", "") turned /v1beta into /beta,
        making the URL point to a non-existent hostname fragment.
        """
        url = "https://api.cohere.com/v1beta"
        self.assertEqual(fix_base_url(url), url)

    def test_proxy_url_containing_cohere_in_path_unchanged(self):
        """A proxy whose path contains 'cohere.com' must not be rewritten.

        Before fix: 'cohere.com' in base_url was True for such a URL, so
        any /v1 in the proxy path would be stripped.
        """
        url = "https://my-proxy.example.com/forward/cohere.com/v1/chat"
        self.assertEqual(fix_base_url(url), url)

    def test_v1_in_middle_of_path_not_stripped(self):
        """Only a trailing /v1 should be removed, not one in the middle."""
        url = "https://api.cohere.com/v1/chat"
        self.assertEqual(fix_base_url(url), url)


class TestWaitTimeout(unittest.TestCase):
    def _make_wait_args(self):
        """Return (cohere_mock, awaitable) suitable for calling wait()."""
        from cohere.utils import wait

        mock_cohere = MagicMock()
        awaitable = MagicMock()
        return mock_cohere, awaitable, wait

    def test_wait_respects_timeout(self):
        """wait() must raise TimeoutError within roughly timeout seconds.

        Before fix: wait() always slept the full interval before checking the
        timeout, so with timeout=0.1 and interval=5 it took 5 s to raise.
        """
        from cohere.utils import wait

        mock_cohere = MagicMock()
        awaitable = MagicMock()

        # Job never reaches a terminal state
        with (
            patch("cohere.utils.get_job", return_value=MagicMock()),
            patch("cohere.utils.get_terminal_states", return_value=set()),
            patch("cohere.utils.get_failed_states", return_value=set()),
            patch("cohere.utils.get_validation_status", return_value="running"),
        ):
            start = time.monotonic()
            with self.assertRaises(TimeoutError):
                wait(mock_cohere, awaitable, timeout=0.15, interval=5.0)
            elapsed = time.monotonic() - start

        # Must finish well before the interval (allow 1 s margin for slow CI)
        self.assertLess(elapsed, 1.0, f"wait() took {elapsed:.2f}s but timeout was 0.15s")

    def test_async_wait_respects_timeout(self):
        """async_wait() must raise TimeoutError within roughly timeout seconds."""
        from cohere.utils import async_wait

        mock_cohere = MagicMock()
        awaitable = MagicMock()

        async def _run():
            with (
                patch("cohere.utils.async_get_job", return_value=MagicMock()),
                patch("cohere.utils.get_terminal_states", return_value=set()),
                patch("cohere.utils.get_failed_states", return_value=set()),
                patch("cohere.utils.get_validation_status", return_value="running"),
            ):
                start = time.monotonic()
                with self.assertRaises(TimeoutError):
                    await async_wait(mock_cohere, awaitable, timeout=0.15, interval=5.0)
                return time.monotonic() - start

        elapsed = asyncio.run(_run())
        self.assertLess(elapsed, 1.0, f"async_wait() took {elapsed:.2f}s but timeout was 0.15s")


if __name__ == "__main__":
    unittest.main()
