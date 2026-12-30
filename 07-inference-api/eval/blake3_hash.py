"""Unkeyed BLAKE3 hashing for prefix-checkpoint identity and filenames.

The live API keys disk checkpoints with the same hash. This module stays
stdlib-only so eval checks can recover a checkpoint depth without extra
packages.
"""

from __future__ import annotations

OUT_LEN = 32
BLOCK_LEN = 64
CHUNK_LEN = 1024

CHUNK_START = 1 << 0
CHUNK_END = 1 << 1
PARENT = 1 << 2
ROOT = 1 << 3

IV = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)
MSG_PERMUTATION = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)


def _add32(left: int, right: int) -> int:
    return (left + right) & 0xFFFFFFFF


def _rotr32(value: int, bits: int) -> int:
    return ((value >> bits) | (value << (32 - bits))) & 0xFFFFFFFF


def _g(state: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    state[a] = _add32(_add32(state[a], state[b]), mx)
    state[d] = _rotr32(state[d] ^ state[a], 16)
    state[c] = _add32(state[c], state[d])
    state[b] = _rotr32(state[b] ^ state[c], 12)
    state[a] = _add32(_add32(state[a], state[b]), my)
    state[d] = _rotr32(state[d] ^ state[a], 8)
    state[c] = _add32(state[c], state[d])
    state[b] = _rotr32(state[b] ^ state[c], 7)


def _round(state: list[int], message: list[int]) -> None:
    _g(state, 0, 4, 8, 12, message[0], message[1])
    _g(state, 1, 5, 9, 13, message[2], message[3])
    _g(state, 2, 6, 10, 14, message[4], message[5])
    _g(state, 3, 7, 11, 15, message[6], message[7])
    _g(state, 0, 5, 10, 15, message[8], message[9])
    _g(state, 1, 6, 11, 12, message[10], message[11])
    _g(state, 2, 7, 8, 13, message[12], message[13])
    _g(state, 3, 4, 9, 14, message[14], message[15])


def _permute(message: list[int]) -> list[int]:
    return [message[index] for index in MSG_PERMUTATION]


def _compress(
    chaining_value: tuple[int, ...],
    block_words: list[int],
    counter: int,
    block_len: int,
    flags: int,
) -> list[int]:
    state = [
        *chaining_value,
        *IV[:4],
        counter & 0xFFFFFFFF,
        (counter >> 32) & 0xFFFFFFFF,
        block_len,
        flags,
    ]
    message = list(block_words)
    for _ in range(6):
        _round(state, message)
        message = _permute(message)
    _round(state, message)
    for index in range(8):
        state[index] ^= state[index + 8]
        state[index + 8] ^= chaining_value[index]
    return state


def _words_from_block(block: bytes) -> list[int]:
    padded = block + b"\x00" * (BLOCK_LEN - len(block))
    return [int.from_bytes(padded[offset : offset + 4], "little") for offset in range(0, BLOCK_LEN, 4)]


def _first_block_flags(flags: int, block_index: int) -> int:
    return flags | CHUNK_START if block_index == 0 else flags


class _Output:
    def __init__(
        self,
        input_chaining_value: tuple[int, ...],
        block_words: list[int],
        counter: int,
        block_len: int,
        flags: int,
    ) -> None:
        self.input_chaining_value = input_chaining_value
        self.block_words = block_words
        self.counter = counter
        self.block_len = block_len
        self.flags = flags

    def chaining_value(self) -> tuple[int, ...]:
        words = _compress(
            self.input_chaining_value,
            self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        )
        return tuple(words[:8])

    def root_bytes(self, length: int = OUT_LEN) -> bytes:
        output = bytearray()
        output_block = 0
        while len(output) < length:
            words = _compress(
                self.input_chaining_value,
                self.block_words,
                output_block,
                self.block_len,
                self.flags | ROOT,
            )
            for word in words:
                output.extend(word.to_bytes(4, "little"))
            output_block += 1
        return bytes(output[:length])


class _ChunkState:
    def __init__(self, key_words: tuple[int, ...], chunk_counter: int, flags: int) -> None:
        self.chaining_value = key_words
        self.chunk_counter = chunk_counter
        self.block = bytearray()
        self.blocks_compressed = 0
        self.flags = flags

    def length(self) -> int:
        return BLOCK_LEN * self.blocks_compressed + len(self.block)

    def update(self, data: bytes) -> None:
        offset = 0
        while offset < len(data):
            if len(self.block) == BLOCK_LEN:
                self.chaining_value = tuple(
                    _compress(
                        self.chaining_value,
                        _words_from_block(bytes(self.block)),
                        self.chunk_counter,
                        BLOCK_LEN,
                        _first_block_flags(self.flags, self.blocks_compressed),
                    )[:8]
                )
                self.blocks_compressed += 1
                self.block = bytearray()
            take = min(BLOCK_LEN - len(self.block), len(data) - offset)
            self.block.extend(data[offset : offset + take])
            offset += take

    def output(self) -> _Output:
        return _Output(
            self.chaining_value,
            _words_from_block(bytes(self.block)),
            self.chunk_counter,
            len(self.block),
            _first_block_flags(self.flags, self.blocks_compressed) | CHUNK_END,
        )


def _parent_output(
    left: tuple[int, ...],
    right: tuple[int, ...],
    key_words: tuple[int, ...],
    flags: int,
) -> _Output:
    return _Output(key_words, [*left, *right], 0, BLOCK_LEN, flags | PARENT)


def _parent_cv(
    left: tuple[int, ...],
    right: tuple[int, ...],
    key_words: tuple[int, ...],
    flags: int,
) -> tuple[int, ...]:
    return _parent_output(left, right, key_words, flags).chaining_value()


class Hasher:
    """Incremental unkeyed BLAKE3 hasher matching the API checkpoint crate."""

    def __init__(self) -> None:
        self._key_words = IV
        self._flags = 0
        self._chunk = _ChunkState(self._key_words, 0, self._flags)
        self._cv_stack: list[tuple[int, ...]] = []

    def copy(self) -> Hasher:
        clone = Hasher()
        clone._chunk = _ChunkState(self._key_words, self._chunk.chunk_counter, self._flags)
        clone._chunk.chaining_value = self._chunk.chaining_value
        clone._chunk.block = bytearray(self._chunk.block)
        clone._chunk.blocks_compressed = self._chunk.blocks_compressed
        clone._cv_stack = list(self._cv_stack)
        return clone

    def update(self, data: bytes) -> Hasher:
        offset = 0
        while offset < len(data):
            if self._chunk.length() == CHUNK_LEN:
                chunk_cv = self._chunk.output().chaining_value()
                total_chunks = self._chunk.chunk_counter + 1
                self._push_chunk_cv(chunk_cv, total_chunks)
                self._chunk = _ChunkState(self._key_words, total_chunks, self._flags)
            take = min(CHUNK_LEN - self._chunk.length(), len(data) - offset)
            self._chunk.update(data[offset : offset + take])
            offset += take
        return self

    def digest(self) -> bytes:
        output = self._chunk.output()
        for chaining_value in reversed(self._cv_stack):
            output = _parent_output(
                chaining_value,
                output.chaining_value(),
                self._key_words,
                self._flags,
            )
        return output.root_bytes()

    def hexdigest(self) -> str:
        return self.digest().hex()

    def _push_chunk_cv(self, new_cv: tuple[int, ...], total_chunks: int) -> None:
        while total_chunks & 1 == 0:
            new_cv = _parent_cv(self._cv_stack.pop(), new_cv, self._key_words, self._flags)
            total_chunks >>= 1
        self._cv_stack.append(new_cv)


def hash_bytes(data: bytes) -> bytes:
    return Hasher().update(data).digest()
