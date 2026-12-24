"""Tests of input kinds, and of the covers of Ogg files (generated sounds only)."""

import io
import types
import wave

import numpy as np
import pytest
from PIL import Image

from su import base
from su.casting import export_audio, to_text, to_wav_bytes
from su.cover_art import embed_image
from su.tests.test_speech_fakes import FakeAudioFile, FakeRecognizer, _ReqErr, _Timeout
from su.tests.test_su import needs_ffmpeg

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
    assert base.transcribe(io.BytesIO(data)) == FakeRecognizer.result
    assert len(heard) == 2


def test_transcribe_an_iterator_of_something_else(heard):
    assert base.transcribe(iter([1, 2, 3])) is None
    assert not heard


@pytest.mark.parametrize("text", ["A: yes", "Q:", "1:30", "a:b"])
def test_text_with_a_colon_is_text(text):
    assert to_text(text) == text


@pytest.mark.parametrize("path", ["C:\\no\\such.txt", "z:/no/such.txt", "/no/such.txt"])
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


@needs_ffmpeg
@pytest.mark.parametrize("codec", ["libopus", "libvorbis"])
def test_cover_of_an_ogg_file(tmp_path, codec):
    import mutagen

    song = tmp_path / "voice.ogg"
    try:
        export_audio(SAMPLES, song, format="ogg", sample_rate=SR, codec=codec)
    except Exception as e:
        pytest.skip(f"this ffmpeg has no {codec}: {e}")
    out = embed_image(song, Image.new("RGB", (8, 8)))
    audio = mutagen.File(out)
    assert type(audio).__name__ == {"libopus": "OggOpus"}.get(codec, "OggVorbis")
    assert len(audio["metadata_block_picture"]) == 1
