"""AES-256-GCM encryption of stored HF tokens with key-id based rotation (spec §12.1)."""

import os
import struct

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_HEADER = struct.Struct(">H")
_NONCE_LEN = 12
_AAD = b"lorahouse:hf_token:v1"


class TokenCipher:
    """Encrypts with the current key and decrypts with any key in the ring.

    Ciphertext layout: ``key_id (u16 BE) || nonce (12 B) || ciphertext+tag``.

    Args:
        keyring: Mapping of key id to 32-byte key.
        current_key_id: Id of the key used for new encryptions.

    Raises:
        ValueError: If the current key id is not in the ring.
    """

    def __init__(self, keyring: dict[int, bytes], current_key_id: int) -> None:
        if current_key_id not in keyring:
            raise ValueError("current key id missing from keyring")
        self._keys = {kid: AESGCM(key) for kid, key in keyring.items()}
        self.current_key_id = current_key_id

    def encrypt(self, plaintext: str) -> bytes:
        """Encrypt a token.

        Args:
            plaintext: The secret token.

        Returns:
            The self-describing ciphertext blob.
        """
        nonce = os.urandom(_NONCE_LEN)
        ct = self._keys[self.current_key_id].encrypt(nonce, plaintext.encode(), _AAD)
        return _HEADER.pack(self.current_key_id) + nonce + ct

    def decrypt(self, blob: bytes) -> str:
        """Decrypt a blob produced by :meth:`encrypt`.

        Args:
            blob: Ciphertext blob.

        Returns:
            The plaintext token.

        Raises:
            KeyError: If the blob's key id is unknown.
            cryptography.exceptions.InvalidTag: If the blob was tampered with.
        """
        (key_id,) = _HEADER.unpack_from(blob)
        nonce = blob[_HEADER.size : _HEADER.size + _NONCE_LEN]
        ct = blob[_HEADER.size + _NONCE_LEN :]
        return self._keys[key_id].decrypt(nonce, ct, _AAD).decode()

    @staticmethod
    def key_id_of(blob: bytes) -> int:
        """Return the key id a blob was encrypted with."""
        return _HEADER.unpack_from(blob)[0]

    @classmethod
    def from_settings(cls, settings: "object") -> "TokenCipher":
        """Build a cipher from :class:`lorahouse.config.Settings`."""
        return cls(settings.token_keyring(), settings.token_enc_key_id)  # type: ignore[attr-defined]
