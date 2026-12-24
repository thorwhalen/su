"""Tests of input kinds, and of the covers of Ogg files (generated sounds only)."""

import io
import os
import struct
import types
import wave

import mutagen
import numpy as np
import pytest
from mutagen.ogg import OggPage
from PIL import Image

from su import base
from su.casting import to_text, to_wav_bytes
from su.cover_art import embed_image
from su.tests.test_speech_fakes import FakeAudioFile, FakeRecognizer, _ReqErr, _Timeout

SR = 48000
SAMPLES = (3000 * np.sin(np.arange(SR // 2) / 20)).astype(np.int16)


@pytest.fixture
def heard(monkeypatch):
    """The WAV files that the (stand-in) recognizer gets"""
    wavs = []

    class AudioFile(FakeAudioFile):
        def __init__(self, src):
            super().__init__(src)
            wavs.append(src)

    sr = types.SimpleNamespace(
        Recognizer=FakeRecognizer,
        AudioFile=AudioFile,
        UnknownValueError=KeyError,
        RequestError=_ReqErr,
        WaitTimeoutError=_Timeout,
    )
    monkeypatch.setattr(FakeRecognizer, "raises", None)
    monkeypatch.setattr(base, "require", lambda *args, **kwargs: sr)
    return wavs


def _chunks(data, size=1000):
    return (data[i : i + size] for i in range(0, len(data), size))


def test_transcribe_an_iterator_of_chunks(heard):
    data = to_wav_bytes(SAMPLES, sample_rate=SR)
    assert base.transcribe(_chunks(data)) == FakeRecognizer.result
    with wave.open(heard[0]) as wav:
        assert wav.getframerate() == SR
        assert wav.readframes(wav.getnframes()) == SAMPLES.tobytes()
    # a file object is an iterator too, of lines
    stream = io.BytesIO(data)
    stream.read()  # it is read from its start all the same
    assert base.transcribe(stream) == FakeRecognizer.result
    assert len(heard) == 2


def test_transcribe_an_iterator_of_something_else(heard):
    assert base.transcribe(iter([1, 2, 3])) is None
    assert not heard


@pytest.mark.parametrize("text", ["A: yes", "Q:", "1:30", "a:b"])
def test_text_with_a_colon_is_text(text):
    assert to_text(text) == text


@pytest.mark.parametrize(
    "path", ["C:\\no\\such.txt", "z:/no/such.txt", f"{os.sep}no-such.txt"]
)
def test_an_absolute_path_is_read(path):
    with pytest.raises(ValueError, match="Failed to read"):
        to_text(path)


def test_no_file_is_written_when_the_image_is_not_one(tmp_path):
    song = tmp_path / "song.mp3"
    song.write_bytes(b"encoded sound")
    with pytest.raises(FileNotFoundError):
        embed_image(song, tmp_path / "missing.png", output_dir=tmp_path / "out")
    with pytest.raises(Exception, match="cannot identify image"):
        embed_image(song, b"not an image")
    assert list(tmp_path.iterdir()) == [song]


VENDOR = struct.pack("<I", 1) + b"x" + struct.pack("<I", 0)
PACKETS = {
    "OggOpus": [
        b"OpusHead" + struct.pack("<BBHIhB", 1, 1, 0, 48000, 0, 0),
        b"OpusTags" + VENDOR,
    ],
    "OggVorbis": [
        b"\x01vorbis" + struct.pack("<IBIiiiBB", 0, 1, 48000, 0, 64000, 0, 0xB8, 1),
        b"\x03vorbis" + VENDOR + b"\x01",
        b"\x05vorbis" + bytes(20),
    ],
}


def _ogg_bytes(kind):
    """A small Ogg file of that kind, made without an encoder"""
    first, headers, last = pages = [OggPage(), OggPage(), OggPage()]
    first.first = last.last = True
    first.packets, headers.packets = PACKETS[kind][:1], PACKETS[kind][1:]
    last.packets = [bytes(10)]
    for sequence, (page, position) in enumerate(zip(pages, [0, 0, 960])):
        page.sequence, page.position = sequence, position
    return b"".join(page.write() for page in pages)


@pytest.mark.parametrize("suffix", [".ogg", ".opus"])
@pytest.mark.parametrize("kind", ["OggOpus", "OggVorbis"])
def test_cover_of_an_ogg_file(tmp_path, kind, suffix):
    song = tmp_path / f"voice{suffix}"
    song.write_bytes(_ogg_bytes(kind))
    audio = mutagen.File(embed_image(song, Image.new("RGB", (8, 8))))
    assert type(audio).__name__ == kind
    assert len(audio["metadata_block_picture"]) == 1
