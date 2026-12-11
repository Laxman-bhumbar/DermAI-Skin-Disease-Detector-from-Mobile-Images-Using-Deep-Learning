"""Create (or promote) an administrator. The password is typed interactively or read from ADMIN_PASSWORD; never stored in code.
  python scripts/create_admin.py --email you@example.com"""
import argparse, getpass, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from sqlalchemy import select  # noqa: E402
from app.database import Base, SessionLocal, engine  # noqa: E402
from app.models import Role, User  # noqa: E402
from app.security import hash_password, password_problems  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--email", required=True); ap.add_argument("--name", default="Administrator")
    ap.add_argument("--role", default="admin", choices=[r.value for r in Role]); a = ap.parse_args()
    pw = os.environ.get("ADMIN_PASSWORD") or getpass.getpass("Password (min 10 chars, upper+lower+digit): ")
    probs = password_problems(pw)
    if probs: sys.exit("Password needs " + ", ".join(probs))
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        u = db.scalar(select(User).where(User.email == a.email.lower()))
        if u: u.role, u.password_hash, u.is_active = a.role, hash_password(pw), True; print(f"Updated existing user -> {a.role}")
        else: db.add(User(email=a.email.lower(), full_name=a.name, role=a.role, password_hash=hash_password(pw))); print(f"Created {a.role}: {a.email}")
        db.commit()


if __name__ == "__main__":
    main()
