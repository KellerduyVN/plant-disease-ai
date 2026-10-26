from io import BytesIO

import pytest
from PIL import Image

from src.inference.input_validation import decode_uploaded_image


class Upload:
    def __init__(self, name, payload):
        self.name = name
        self.payload = payload

    def getvalue(self):
        return self.payload


def _png_bytes():
    buffer = BytesIO()
    Image.new("RGBA", (12, 8), (30, 120, 20, 100)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_decode_upload_converts_to_rgb_and_keeps_bytes_in_memory():
    upload = Upload("leaf.png", _png_bytes())
    image = decode_uploaded_image(upload)
    assert image.mode == "RGB"
    assert image.size == (12, 8)
    assert upload.payload


def test_rejects_unsupported_extension_and_mismatched_content():
    with pytest.raises(ValueError, match="extension"):
        decode_uploaded_image(Upload("leaf.gif", _png_bytes()))
    with pytest.raises(ValueError, match="content"):
        decode_uploaded_image(Upload("leaf.jpg", _png_bytes()))


def test_rejects_empty_oversized_and_corrupt_uploads():
    with pytest.raises(ValueError, match="empty"):
        decode_uploaded_image(Upload("empty.png", b""))
    with pytest.raises(ValueError, match="limit"):
        decode_uploaded_image(Upload("large.png", b"12345"), max_bytes=4)
    with pytest.raises(ValueError, match="corrupted"):
        decode_uploaded_image(Upload("broken.png", b"not an image"))
