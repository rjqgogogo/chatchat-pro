from fastapi import FastAPI
from fastapi.testclient import TestClient

from chatchat_pro.api.ui import router


def test_local_demo_ui_contains_upload_query_and_citation_controls() -> None:
    app = FastAPI()
    app.include_router(router)
    response = TestClient(app).get("/chatpro")
    assert response.status_code == 200
    assert 'type="file"' in response.text
    assert "/api/chatpro/v1/chat/stream" in response.text
    assert "citations" in response.text
