"""Unit tests for the AWS streaming parser incremental JSON fix.

Regression for: https://github.com/cohere-ai/cohere-python/issues/856

The old parser accumulated bytes and tried to parse the whole buffer as a
single JSON object. When one chunk contained two complete JSON objects the
buffer could never parse as a single object, so it was never consumed and
every following event was swallowed silently.

The fix decodes incrementally: it consumes all complete JSON objects from the
buffer in each iteration and keeps any partial tail for the next chunk.
"""

import json
import unittest

from cohere.manually_maintained.cohere_aws.mode import Mode


def _make_payload(data: bytes, mode: Mode) -> dict:
    """Wrap raw bytes in the dict structure the stream yields."""
    if mode == Mode.SAGEMAKER:
        return {"PayloadPart": {"Bytes": data}}
    return {"chunk": {"bytes": data}}


class TestStreamingGenerationsParser(unittest.TestCase):
    """Tests for StreamingGenerations (generation.py)."""

    def _stream(self, chunks: list[bytes], mode: Mode = Mode.BEDROCK):
        from cohere.manually_maintained.cohere_aws.generation import StreamingGenerations

        payloads = [_make_payload(chunk, mode) for chunk in chunks]
        sg = StreamingGenerations(iter(payloads), mode)
        return list(sg)

    def _event(self, **kwargs) -> bytes:
        return json.dumps(kwargs).encode()

    def test_single_object_per_chunk(self):
        """Normal case: one JSON object per chunk."""
        chunks = [
            self._event(text="hello ", is_finished=False, index=0),
            self._event(text="world", is_finished=False, index=0),
        ]
        items = self._stream(chunks)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].text, "hello ")
        self.assertEqual(items[1].text, "world")

    def test_two_objects_in_one_chunk(self):
        """Regression: two complete JSON objects in one chunk must both be yielded.

        Before fix: the buffer contained '{}{}' which never parsed as a single
        JSON object, so it was never consumed and both events were lost.
        """
        combined = (
            self._event(text="first ", is_finished=False, index=0)
            + self._event(text="second", is_finished=False, index=0)
        )
        items = self._stream([combined])
        self.assertEqual(len(items), 2, f"Expected 2 items, got {len(items)}: {items}")
        self.assertEqual(items[0].text, "first ")
        self.assertEqual(items[1].text, "second")

    def test_object_split_across_chunks(self):
        """A JSON object split at an arbitrary byte boundary must still be parsed."""
        full = self._event(text="hello", is_finished=False, index=0)
        mid = len(full) // 2
        items = self._stream([full[:mid], full[mid:]])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].text, "hello")

    def test_multibyte_utf8_split_across_chunks(self):
        """A multibyte UTF-8 character split at a chunk boundary must not raise.

        Before fix: bytes.decode('utf-8') raised UnicodeDecodeError, which was
        not caught, so the whole iteration aborted.
        """
        # U+1F600 (😀) is 4 bytes in UTF-8
        emoji = "😀"
        full = self._event(text=emoji, is_finished=False, index=0)
        # Split in the middle of the emoji bytes
        items = self._stream([full[:-1], full[-1:]])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].text, emoji)

    def test_sagemaker_mode(self):
        """The SageMaker payload wrapper is handled correctly."""
        chunks = [self._event(text="sm", is_finished=False, index=0)]
        items = self._stream(chunks, mode=Mode.SAGEMAKER)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].text, "sm")


class TestStreamingChatParser(unittest.TestCase):
    """Tests for StreamingChat (chat.py)."""

    def _stream(self, chunks: list[bytes], mode: Mode = Mode.BEDROCK):
        from cohere.manually_maintained.cohere_aws.chat import StreamingChat

        payloads = [_make_payload(chunk, mode) for chunk in chunks]
        sc = StreamingChat(iter(payloads), mode)
        return list(sc)

    def _event(self, **kwargs) -> bytes:
        return json.dumps(kwargs).encode()

    def test_two_objects_in_one_chunk(self):
        """Regression: two complete JSON objects in one chunk must both be yielded."""
        combined = (
            self._event(event_type="stream-start", conversation_id="c1", generation_id="g1")
            + self._event(event_type="text-generation", text="hello")
        )
        items = self._stream([combined])
        self.assertEqual(len(items), 2, f"Expected 2 items, got {len(items)}: {items}")
        from cohere.manually_maintained.cohere_aws.chat import StreamStart, StreamTextGeneration
        self.assertIsInstance(items[0], StreamStart)
        self.assertIsInstance(items[1], StreamTextGeneration)
        self.assertEqual(items[1].text, "hello")

    def test_index_advances_per_yielded_item(self):
        """The event index must increment for each yielded item."""
        chunks = [
            self._event(event_type="text-generation", text="a"),
            self._event(event_type="text-generation", text="b"),
        ]
        items = self._stream(chunks)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].index, 0)
        self.assertEqual(items[1].index, 1)

    def test_object_split_across_chunks(self):
        """A JSON object split at a byte boundary must still be parsed."""
        full = self._event(event_type="text-generation", text="split")
        mid = len(full) // 2
        items = self._stream([full[:mid], full[mid:]])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].text, "split")


if __name__ == "__main__":
    unittest.main()
