"""AES-GCM token encryption with key rotation."""

import os

import pytest
from cryptography.exceptions import InvalidTag

from lorahouse.auth.crypto import TokenCipher


def test_roundtrip_and_rotation() -> None:
    old, new = os.urandom(32), os.urandom(32)
    v1 = TokenCipher({1: old}, 1)
    blob = v1.encrypt("hf_secret_token")
    assert b"hf_secret_token" not in blob
    assert TokenCipher.key_id_of(blob) == 1
    v2 = TokenCipher({1: old, 2: new}, 2)
    assert v2.decrypt(blob) == "hf_secret_token"
    assert TokenCipher.key_id_of(v2.encrypt("x")) == 2


def test_tamper_detected() -> None:
    cipher = TokenCipher({1: os.urandom(32)}, 1)
    blob = bytearray(cipher.encrypt("token"))
    blob[-1] ^= 1
    with pytest.raises(InvalidTag):
        cipher.decrypt(bytes(blob))


def test_settings_keyring(settings) -> None:
    cipher = TokenCipher.from_settings(settings)
    assert cipher.decrypt(cipher.encrypt("abc")) == "abc"
