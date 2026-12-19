def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"ok": True}


def test_unauthenticated_request_returns_401(client):
    r = client.get("/api/kanban/cards")
    assert r.status_code == 401


def test_wrong_password_rejected(client):
    r = client.post("/api/auth/login", json={"password": "wrong"})
    assert r.status_code == 401


def test_correct_password_grants_session(authed_client):
    r = authed_client.get("/api/kanban/cards")
    assert r.status_code == 200


def test_logout_revokes_session(authed_client):
    r = authed_client.post("/api/auth/logout")
    assert r.status_code == 200
    r = authed_client.get("/api/kanban/cards")
    assert r.status_code == 401


def test_me_reports_unauthenticated_without_cookie(client):
    r = client.get('/api/auth/me')
    assert r.status_code == 200
    assert r.json() == {"authenticated": False}


def test_me_reports_authenticated_with_valid_cookie(authed_client):
    r = authed_client.get('/api/auth/me')
    assert r.status_code == 200
    assert r.json() == {"authenticated": True}


def test_login_requires_configured_password(client, monkeypatch):
    monkeypatch.delenv("WEBUI_PASSWORD", raising=False)
    monkeypatch.setenv("WEBUI_PASSWORD", "")
    r = client.post("/api/auth/login", json={"password": "anything"})
    assert r.status_code == 500


def test_login_rate_limited_after_repeated_attempts(client):
    # 10 ครั้งแรกใน 1 นาที ยังตอบปกติ (401 รหัสผิด) — ครั้งที่ 11 ต้องโดน 429
    for _ in range(10):
        r = client.post("/api/auth/login", json={"password": "wrong"})
        assert r.status_code == 401
    r = client.post("/api/auth/login", json={"password": "wrong"})
    assert r.status_code == 429

    # แม้รหัสถูกก็ยังโดนบล็อกจนกว่าหน้าต่างเวลาจะผ่านไป — กัน timing oracle
    r = client.post("/api/auth/login", json={"password": "test-password"})
    assert r.status_code == 429


def _loopback_client(client):
    from fastapi.testclient import TestClient

    return TestClient(client.app, client=("127.0.0.1", 50000))


def test_local_bypass_lets_loopback_requests_in_when_enabled(client, monkeypatch):
    monkeypatch.setenv("WEBUI_AUTH_BYPASS_LOCAL", "1")
    local = _loopback_client(client)
    assert local.get("/api/kanban/cards").status_code == 200
    assert local.get("/api/auth/me").json() == {"authenticated": True}


def test_local_bypass_off_by_default(client, monkeypatch):
    monkeypatch.delenv("WEBUI_AUTH_BYPASS_LOCAL", raising=False)
    assert _loopback_client(client).get("/api/kanban/cards").status_code == 401


def test_local_bypass_refuses_proxied_or_remote_requests(client, monkeypatch):
    monkeypatch.setenv("WEBUI_AUTH_BYPASS_LOCAL", "1")
    local = _loopback_client(client)
    # A tunnel/reverse proxy terminates on loopback but forwards the real client address.
    assert local.get("/api/kanban/cards", headers={"X-Forwarded-For": "203.0.113.7"}).status_code == 401
    assert local.get("/api/kanban/cards", headers={"CF-Connecting-IP": "203.0.113.7"}).status_code == 401
    # Non-loopback peer (TestClient default host is 'testclient').
    assert client.get("/api/kanban/cards").status_code == 401
