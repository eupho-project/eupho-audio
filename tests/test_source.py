"""本地合成原件：短读、长度、摘要、停滞与 EOF。"""

import asyncio
import hashlib
import io
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from modules.ambient import source
from modules.ambient.pcm import MAX_INPUT


class InputStreamTests(IsolatedAsyncioTestCase):
    async def test_exact_size_and_digest_across_chunks(self) -> None:
        data = bytes(range(256)) * 5001
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()
        out = io.BytesIO()
        with patch.object(reader, "read", wraps=reader.read) as read:
            digest = await source.receive_source(reader, len(data), out)
        self.assertEqual(out.getvalue(), data)
        self.assertEqual(digest, hashlib.sha256(data).hexdigest())
        self.assertGreater(read.await_count, 2)
        self.assertTrue(all(0 < c.args[0] <= 65536 for c in read.await_args_list))
        read.assert_awaited_with(1)

    async def test_invalid_size_truncation_and_excess(self) -> None:
        for size in (0, -1, True, MAX_INPUT + 1):
            with self.assertRaises(ValueError):
                await source.receive_source(asyncio.StreamReader(), size, io.BytesIO())
        for data, error in ((b"a", EOFError), (b"abc", ValueError)):
            reader = asyncio.StreamReader()
            reader.feed_data(data)
            reader.feed_eof()
            with self.assertRaises(error):
                await source.receive_source(reader, 2, io.BytesIO())

    async def test_partial_write(self) -> None:
        reader = asyncio.StreamReader()
        reader.feed_data(b"ab")
        reader.feed_eof()
        out = Mock()
        out.write.return_value = 1
        with self.assertRaises(OSError):
            await source.receive_source(reader, 2, out)

    async def test_stall_before_or_after_last_byte(self) -> None:
        for data in (b"", b"a", b"ab"):
            reader = asyncio.StreamReader()
            reader.feed_data(data)
            with (
                patch.object(source, "READ_TIMEOUT", 0.01),
                self.assertRaises(TimeoutError),
            ):
                await source.receive_source(reader, 2, io.BytesIO())
