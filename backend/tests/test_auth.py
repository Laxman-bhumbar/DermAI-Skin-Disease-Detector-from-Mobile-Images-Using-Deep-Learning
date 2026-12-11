from conftest import PW, add_user, login
from app.models import Role


def test_register_login_me(client):
    r = client.post("/api/auth/register", json={"email": "A@Example.com", "password": PW}); assert r.status_code == 201
    assert r.json()["user"]["role"] == "patient" and r.json()["user"]["email"] == "a@example.com"
    h = {"Authorization": f"Bearer {r.json()['access_token']}"}
    assert client.get("/api/auth/me", headers=h).json()["email"] == "a@example.com"


def test_weak_password_and_duplicate(client):
    assert client.post("/api/auth/register", json={"email": "x@example.com", "password": "short"}).status_code == 422
    client.post("/api/auth/register", json={"email": "x@example.com", "password": PW})
    assert client.post("/api/auth/register", json={"email": "x@example.com", "password": PW}).status_code == 409


def test_cannot_self_register_privileged_role(client):
    r = client.post("/api/auth/register", json={"email": "evil@example.com", "password": PW, "role": "admin"})
    assert r.json()["user"]["role"] == "patient"


def test_oauth2_password_form(client, patient):
    r = client.post("/api/auth/token", data={"username": "pat@example.com", "password": PW}); assert r.status_code == 200


def test_lockout_after_failed_logins(client, patient):
    for _ in range(5):
        assert client.post("/api/auth/login", json={"email": "pat@example.com", "password": "wrong-pass-1A"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "pat@example.com", "password": PW}).status_code == 429


def test_refresh_rotation_and_logout(client):
    t = client.post("/api/auth/register", json={"email": "r@example.com", "password": PW}).json()
    t2 = client.post("/api/auth/refresh", json={"refresh_token": t["refresh_token"]}); assert t2.status_code == 200
    assert client.post("/api/auth/refresh", json={"refresh_token": t["refresh_token"]}).status_code == 401  # single use
    h = {"Authorization": f"Bearer {t2.json()['access_token']}"}
    assert client.post("/api/auth/logout", json={"refresh_token": t2.json()["refresh_token"]}, headers=h).status_code == 204
    assert client.get("/api/auth/me", headers=h).status_code == 401  # session revoked -> access token dead too


def test_change_password_revokes_sessions(client, patient):
    assert client.post("/api/auth/change-password", json={"current_password": PW, "new_password": "N3wStrongPass!!"}, headers=patient).status_code == 204
    assert client.get("/api/auth/me", headers=patient).status_code == 401
    assert client.post("/api/auth/login", json={"email": "pat@example.com", "password": "N3wStrongPass!!"}).status_code == 200


def test_rbac_admin_endpoints(client, patient, clinician, admin):
    assert client.get("/api/admin/users", headers=patient).status_code == 403
    assert client.get("/api/admin/users", headers=clinician).status_code == 403
    assert client.get("/api/admin/users", headers=admin).status_code == 200
    assert client.get("/api/cases").status_code == 401


def test_admin_creates_and_changes_roles_and_audit(client, admin):
    r = client.post("/api/admin/users", json={"email": "newdoc@example.com", "password": PW, "role": "clinician"}, headers=admin); assert r.status_code == 201
    uid = r.json()["id"]
    assert client.patch(f"/api/admin/users/{uid}", json={"role": "researcher"}, headers=admin).json()["role"] == "researcher"
    assert client.patch(f"/api/admin/users/{uid}", json={"role": "wizard"}, headers=admin).status_code == 422
    acts = [a["action"] for a in client.get("/api/admin/audit", headers=admin).json()]
    assert "admin.user_create" in acts and "admin.user_update" in acts and "auth.login" in acts


def test_disabled_user_cannot_use_token(client, admin):
    uid = add_user("tmp@example.com", Role.patient.value); h = login(client, "tmp@example.com")
    client.patch(f"/api/admin/users/{uid}", json={"is_active": False}, headers=admin)
    assert client.get("/api/auth/me", headers=h).status_code == 401
