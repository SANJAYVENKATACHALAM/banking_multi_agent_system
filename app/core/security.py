from datetime import datetime, timedelta, timezone
from secrets import token_urlsafe

from jose import JWTError, jwt
from pwdlib import PasswordHash
from pwdlib.exceptions import HashVerificationError, UnknownHashError

from app.core.config import settings

JWT_ALGORITHM = "HS256"
JWT_ISSUER = "bankmind-ai"
JWT_AUDIENCE = "bankmind-api"
ACCESS_TOKEN_TTL = timedelta(minutes=15)

password_hasher = PasswordHash.recommended()
DUMMY_PASSWORD_HASH = password_hasher.hash(token_urlsafe(32))


class AuthenticationConfigurationError(Exception):
    """Raised when authentication secrets are not configured safely."""


class InvalidAccessToken(Exception):
    """Raised when an access token is invalid or cannot be trusted."""


def get_jwt_signing_key() -> str:
    configured_key = settings.jwt_secret_key
    if configured_key is None:
        raise AuthenticationConfigurationError

    secret = configured_key.get_secret_value()
    if len(secret.encode("utf-8")) < 32:
        raise AuthenticationConfigurationError

    return secret


def hash_password(password: str) -> str:
    return password_hasher.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    try:
        return password_hasher.verify(password, hashed_password)
    except (HashVerificationError, UnknownHashError):
        return False


def create_access_token(user_id: int) -> str:
    now = datetime.now(timezone.utc)
    claims = {
        "sub": str(user_id),
        "iat": int(now.timestamp()),
        "exp": int((now + ACCESS_TOKEN_TTL).timestamp()),
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "token_type": "access",
    }
    return jwt.encode(claims, get_jwt_signing_key(), algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> int:
    try:
        claims = jwt.decode(
            token,
            get_jwt_signing_key(),
            algorithms=[JWT_ALGORITHM],
            audience=JWT_AUDIENCE,
            issuer=JWT_ISSUER,
        )
    except (AuthenticationConfigurationError, JWTError) as error:
        raise InvalidAccessToken from error

    subject = claims.get("sub")
    if (
        claims.get("token_type") != "access"
        or not isinstance(subject, str)
        or not subject.isdecimal()
    ):
        raise InvalidAccessToken

    user_id = int(subject)
    if user_id < 1:
        raise InvalidAccessToken

    return user_id
