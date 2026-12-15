"""Password hashing, JWT issue/verify, role checks and brute-force lockout."""
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import settings
from .db import get_db
from .models import Role, User

oauth2 = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


def hash_password(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()


def verify_password(pw: str, hashed: str) -> bool:
    return bcrypt.checkpw(pw.encode(), hashed.encode())


def create_token(user: User) -> str:
    now = datetime.now(timezone.utc)
    claims = {"sub": user.username, "role": user.role.value, "iat": now,
              "exp": now + timedelta(minutes=settings.JWT_TTL_MINUTES)}
    return jwt.encode(claims, settings.JWT_SECRET, algorithm="HS256")


class LoginGuard:
    """Locks a username after N failed logins in a rolling window."""

    def __init__(self):
        self.failures: dict[str, list[float]] = defaultdict(list)

    def _recent(self, username: str) -> list[float]:
        cutoff = time.time() - settings.LOGIN_LOCK_SECONDS
        self.failures[username] = [t for t in self.failures[username] if t > cutoff]
        return self.failures[username]

    def is_locked(self, username: str) -> bool:
        return len(self._recent(username)) >= settings.LOGIN_MAX_FAILURES

    def fail(self, username: str) -> None:
        self.failures[username].append(time.time())

    def reset(self, username: str | None = None) -> None:
        if username is None:
            self.failures.clear()
        else:
            self.failures.pop(username, None)


login_guard = LoginGuard()


def get_current_user(token: str = Depends(oauth2), db: Session = Depends(get_db)) -> User:
    try:
        claims = jwt.decode(token, settings.JWT_SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token",
                            headers={"WWW-Authenticate": "Bearer"})
    user = db.scalar(select(User).where(User.username == claims.get("sub")))
    if not user:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Unknown user")
    return user


def require_role(*roles: Role):
    def checker(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN,
                                f"Requires role {' or '.join(r.value for r in roles)}")
        return user
    return checker
