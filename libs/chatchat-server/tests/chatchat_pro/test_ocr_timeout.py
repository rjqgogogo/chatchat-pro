import asyncio

import pytest

from chatchat_pro.ingestion.parsers import OCRFallbackAdapter, OCRTimeoutError


@pytest.mark.asyncio
async def test_ocr_adapter_times_out_slow_async_recognizer():
    async def recognize(_page: int, _image: bytes) -> str:
        await asyncio.sleep(0.05)
        return "迟到的 OCR"

    adapter = OCRFallbackAdapter(recognize, timeout=0.001)
    with pytest.raises(OCRTimeoutError):
        await adapter.recognize_page(1, b"image")
