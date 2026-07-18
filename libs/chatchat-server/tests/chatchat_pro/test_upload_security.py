import io
import zipfile

import pytest
from fastapi import HTTPException

from chatchat_pro.api.router import _safe_upload_filename, _validate_upload_content


def test_upload_path_is_reduced_to_a_single_filename_component() -> None:
    assert _safe_upload_filename("..\\..\\outside.md") == "outside.md"
    assert _safe_upload_filename("/tmp/outside.md") == "outside.md"


def test_upload_security_rejects_extension_mime_and_pdf_signature_mismatch() -> None:
    with pytest.raises(HTTPException) as unsupported:
        _validate_upload_content("payload.exe", "application/octet-stream", b"MZ")
    assert unsupported.value.status_code == 415

    with pytest.raises(HTTPException) as mime:
        _validate_upload_content("report.pdf", "text/plain", b"%PDF-1.7")
    assert mime.value.status_code == 415

    with pytest.raises(HTTPException) as signature:
        _validate_upload_content("report.pdf", "application/pdf", b"not-a-pdf")
    assert signature.value.status_code == 422


def test_docx_zip_bomb_ratio_is_rejected() -> None:
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "0" * (2 * 1024 * 1024))
    with pytest.raises(HTTPException) as error:
        _validate_upload_content(
            "report.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            payload.getvalue(),
        )
    assert error.value.status_code == 422
