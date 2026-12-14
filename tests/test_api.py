def test_health(client_no_models):
    r = client_no_models.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["classifier_loaded"] is False
    assert body["ner_loaded"] is False


def test_health_reports_models(client_with_models):
    body = client_with_models.get("/health").json()
    assert body["classifier_loaded"] and body["ner_loaded"]


def test_extract_without_models_returns_503(client_no_models, png_bytes):
    r = client_no_models.post("/extract", files={"file": ("a.png", png_bytes, "image/png")})
    assert r.status_code == 503


def test_extract_invalid_file_returns_400(client_with_models):
    r = client_with_models.post("/extract", files={"file": ("a.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_extract_success(client_with_models, png_bytes):
    r = client_with_models.post("/extract", files={"file": ("a.png", png_bytes, "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "Invoice 2024"
    assert body["document_type"]["label"] == "invoice"
    assert body["entities"][0]["label"] == "DATE"
