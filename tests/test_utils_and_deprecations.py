"""Regression tests for utils timeout/logging/errors and deprecation cleanups (#873)."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from cohere import CreateEmbedJobResponse, Dataset, DatasetPart, EmbedJob
from cohere.manually_maintained import tokenizers as local_tokenizers
from cohere.utils import DATASET_DOWNLOAD_TIMEOUT, SdkUtils, async_wait, dataset_generator, get_failed_states, wait


def test_get_failed_states_has_expected_values() -> None:
    assert get_failed_states() == {"unknown", "failed", "skipped", "cancelled"}


def test_wait_does_not_print_to_stdout_and_raises_runtime_error_on_failure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    co = MagicMock()
    co.embed_jobs.get.side_effect = [
        SimpleNamespace(job_id="j1", status="processing"),
        EmbedJob(
            job_id="j1",
            status="failed",
            model="embed-english-v3.0",
            truncate="END",
            created_at="2026-01-01T00:00:00Z",  # type: ignore[arg-type]
            input_dataset_id="ds-1",
        ),
    ]
    awaitable = CreateEmbedJobResponse(job_id="j1")

    with pytest.raises(RuntimeError, match="failed"):
        wait(co, awaitable, interval=0)

    captured = capsys.readouterr()
    assert captured.out == ""


@pytest.mark.asyncio
async def test_async_wait_does_not_print_to_stdout_and_raises_runtime_error_on_failure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    co = MagicMock()
    responses = iter(
        [
            SimpleNamespace(job_id="j2", status="processing"),
            EmbedJob(
                job_id="j2",
                status="failed",
                model="embed-english-v3.0",
                truncate="END",
                created_at="2026-01-01T00:00:00Z",  # type: ignore[arg-type]
                input_dataset_id="ds-1",
            ),
        ]
    )

    async def fake_get(id: str):  # type: ignore[no-untyped-def]
        return next(responses)

    co.embed_jobs.get = fake_get
    awaitable = CreateEmbedJobResponse(job_id="j2")

    with pytest.raises(RuntimeError, match="failed"):
        await async_wait(co, awaitable, interval=0)

    captured = capsys.readouterr()
    assert captured.out == ""


def test_dataset_generator_passes_default_timeout() -> None:
    ds = Dataset(
        id="ds-1",
        name="n",
        created_at="2026-01-01T00:00:00Z",  # type: ignore[arg-type]
        updated_at="2026-01-01T00:00:00Z",  # type: ignore[arg-type]
        dataset_type="embed-input",
        validation_status="validated",
        dataset_parts=[DatasetPart(id="p1", name="part", url="https://example.com/part.avro")],
    )
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.raw = b""

    with patch("cohere.utils.requests.get", return_value=mock_resp) as mock_get, patch(
        "cohere.utils.reader", return_value=iter([{"text": "hi"}])
    ):
        rows = list(dataset_generator(ds))

    assert rows == [{"text": "hi"}]
    mock_get.assert_called_once_with("https://example.com/part.avro", stream=True, timeout=DATASET_DOWNLOAD_TIMEOUT)


def test_save_dataset_invalid_format_raises_value_error() -> None:
    with pytest.raises(ValueError, match="unsupported format"):
        SdkUtils.save_dataset(MagicMock(), "out.txt", format="parquet")  # type: ignore[arg-type]


def test_tokenizers_uses_logger_warning_not_deprecated_warn(caplog: pytest.LogCaptureFixture) -> None:
    co = MagicMock()
    co._cache_get.return_value = None
    co.models.get.return_value = SimpleNamespace(tokenizer_url="https://example.com/tok.json")
    mock_resp = MagicMock()
    mock_resp.text = "{}"

    with patch("cohere.manually_maintained.tokenizers._get_tokenizer_config_size", side_effect=RuntimeError("boom")), patch(
        "cohere.manually_maintained.tokenizers.requests.get", return_value=mock_resp
    ), patch("cohere.manually_maintained.tokenizers.Tokenizer.from_str", return_value=MagicMock()):
        with caplog.at_level(logging.WARNING, logger="cohere.manually_maintained.tokenizers"):
            local_tokenizers.get_hf_tokenizer(co, "command-r")

    assert "Failed to get the size of the tokenizer config" in caplog.text
