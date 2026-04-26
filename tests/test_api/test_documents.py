import io

import pytest


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_list_documents_empty(client):
    r = client.get("/api/v1/documents/")
    assert r.status_code == 200
    assert r.json()["documents"] == []
    assert r.json()["total"] == 0


def test_upload_txt_document(client):
    content = b"Hello world! " * 50
    r = client.post(
        "/api/v1/documents/upload",
        files={"file": ("test.txt", io.BytesIO(content), "text/plain")},
    )
    assert r.status_code == 201
    data = r.json()
    assert data["filename"] == "test.txt"
    assert data["size_bytes"] == len(content)
    assert "id" in data
    return data["id"]


def test_upload_unsupported_type_rejected(client):
    r = client.post(
        "/api/v1/documents/upload",
        files={"file": ("bad.exe", b"MZ...", "application/octet-stream")},
    )
    assert r.status_code == 415


def test_get_document_not_found(client):
    r = client.get("/api/v1/documents/nonexistent-id")
    assert r.status_code == 404


def test_document_lifecycle(client):
    content = b"Test document content. " * 20
    # Upload
    r = client.post(
        "/api/v1/documents/upload",
        files={"file": ("lifecycle.txt", io.BytesIO(content), "text/plain")},
    )
    assert r.status_code == 201
    doc_id = r.json()["id"]

    # List
    r = client.get("/api/v1/documents/")
    ids = [d["id"] for d in r.json()["documents"]]
    assert doc_id in ids

    # Get
    r = client.get(f"/api/v1/documents/{doc_id}")
    assert r.status_code == 200
    assert r.json()["id"] == doc_id

    # Delete
    r = client.delete(f"/api/v1/documents/{doc_id}")
    assert r.status_code == 204

    # Confirm gone
    r = client.get(f"/api/v1/documents/{doc_id}")
    assert r.status_code == 404
