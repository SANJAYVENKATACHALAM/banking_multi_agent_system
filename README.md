# BankMind AI

A FastAPI foundation for the BankMind AI multi-agent banking operations system.

## Structure

- `app/` - Canonical FastAPI application package
- `app/core/` - Shared application configuration
- `app/database/` - SQLAlchemy engine and session dependency
- `app/models/` - Existing banking database models
- `app/routers/` - API route modules
- `banking_agent_system/` - Preserved package scaffold; not the API entry point
- `migrations/` - Existing Alembic environment and migration history
- `tests/` - Automated tests
- `data/` - Local application data
- `logs/` - Local application logs

## Setup

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and provide values for the environment variables used by the application.

## Run the API

From the project root with the virtual environment activated:

```powershell
uvicorn app.main:app --reload
```

The API provides:

- `GET /` - Application name, version, and status
- `GET /health` - Application health
- `GET /health/database` - Database connectivity health
- `POST /auth/register` - Register a user
- `POST /auth/login` - Obtain a short-lived access token
- `GET /auth/me` - Return the authenticated user's profile
- `GET /banking/accounts` - List the authenticated user's accounts
- `GET /banking/accounts/{id}` - Retrieve an owned account (number masked)
- `GET /banking/accounts/{id}/balance` - Retrieve an owned account balance
- `GET /banking/accounts/{id}/transactions` - Paginated, filterable history
- `POST /banking/accounts/{id}/deposits` - Development/test sandbox top-up only
- `POST /banking/accounts/{id}/withdrawals` - Withdraw from an owned account
- `POST /banking/transfers` - Transfer between two of the user's own accounts

## Authentication configuration

Authentication requires `JWT_SECRET_KEY` in the process environment or local `.env`.
Use a randomly generated value with at least 32 bytes of entropy; do not commit it.
For example, set it for the current PowerShell session with:

```powershell
$env:JWT_SECRET_KEY = (& .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))")
```

Access tokens expire after 15 minutes. Refresh tokens are not issued; users must
authenticate again after expiry. If the signing key is missing or too short, auth
routes fail closed while health endpoints remain available.

## Banking operations

Money amounts must be JSON decimal strings, such as `"125.50"`. Phase 5 supports
INR only, uses no floating-point arithmetic, charges no fees, and applies these
initial development limits:

- Deposits: ₹1–₹1,00,000 per operation; ₹2,00,000 per user per India calendar day.
- Withdrawals: ₹1–₹50,000 per operation; ₹50,000 per user per India calendar day.
- Transfers: ₹1–₹50,000 per operation; ₹1,00,000 per user per India calendar day.
- Withdrawal and transfer daily limits are separate; combined outgoing limit is
  therefore up to ₹1,50,000 per user per India calendar day.

All three mutation endpoints require a UUID `Idempotency-Key` header. Repeating
the same request replays its original result; reusing the key for a different
request returns HTTP 409. Successful operations, balances, ledger rows, and audit
records are committed atomically. Transfers create a linked debit and credit.

Deposits are disabled by default and unavailable in production. A development or
test environment may enable `ALLOW_SANDBOX_DEPOSITS=true` for synthetic top-ups;
this is not a payment settlement integration and must not be used to represent
real funds.

The additive migration `3a7f9c2d1e6b` adds durable idempotency/operation records
and nullable transaction correlation. It must be reviewed and applied to the
intended database before using banking mutation endpoints. It has not been
applied by this development task.

Run the test suite with:

```powershell
python -m pytest -q
```

PostgreSQL locking tests are skipped unless `BANKMIND_TEST_DATABASE_URL` points
to a dedicated database named `bankmind_test`. Those tests create and remove a
uniquely named temporary schema in that database; never point this variable at
`bankmind_db` or another database containing data you need to preserve.
