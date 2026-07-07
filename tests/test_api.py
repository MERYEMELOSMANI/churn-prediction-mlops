def test_health(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_info_reports_local_fallback(api_client):
    response = api_client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["model_source"] == "local_fallback"


def test_predict_valid_customer_returns_probability(api_client, valid_customer_payload):
    response = api_client.post("/predict", json=valid_customer_payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in {"Yes", "No"}


def test_predict_invalid_category_returns_422(api_client, valid_customer_payload):
    invalid_payload = {**valid_customer_payload, "Contract": "Bad-Value"}
    response = api_client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


def test_predict_batch(api_client, valid_customer_payload):
    response = api_client.post("/predict", json=[valid_customer_payload, valid_customer_payload])
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, list)
    assert len(body) == 2
