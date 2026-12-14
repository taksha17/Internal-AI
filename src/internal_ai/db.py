"""SQLite storage: connection handling and schema.

The audit table is protected by triggers so that side-effecting history cannot
be edited or removed by an agent (NFR: Auditability, FR-20).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from internal_ai.dialects import postgres_schema, split_statements

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL,
    owner_role TEXT NOT NULL,
    state TEXT NOT NULL,
    dependencies TEXT NOT NULL DEFAULT '[]',
    acceptance_criteria TEXT NOT NULL DEFAULT '[]',
    cost_estimate_usd REAL NOT NULL DEFAULT 0,
    cost_cap_usd REAL NOT NULL DEFAULT 0,
    actual_cost_usd REAL NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    review_attempts INTEGER NOT NULL DEFAULT 0,
    artifacts TEXT NOT NULL DEFAULT '[]',
    reviewer_role TEXT,
    gate_id TEXT,
    milestone TEXT,
    blocked_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    last_state_change TEXT,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_tasks_state ON tasks(state);
CREATE INDEX IF NOT EXISTS idx_tasks_owner ON tasks(owner_role);

CREATE TABLE IF NOT EXISTS task_events (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    from_state TEXT,
    to_state TEXT NOT NULL,
    actor TEXT NOT NULL,
    actor_kind TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_task_events_task ON task_events(task_id);

CREATE TABLE IF NOT EXISTS cases (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    client TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    subject_ref TEXT NOT NULL DEFAULT '',
    tenant TEXT NOT NULL DEFAULT 'default',
    state TEXT NOT NULL,
    owner TEXT NOT NULL DEFAULT '',
    reviewer TEXT NOT NULL DEFAULT '',
    sla_due_at TEXT NOT NULL DEFAULT '',
    model_id TEXT NOT NULL DEFAULT '',
    prompt_id TEXT NOT NULL DEFAULT '',
    dataset_versions TEXT NOT NULL DEFAULT '[]',
    cost_usd REAL NOT NULL DEFAULT 0,
    returns INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    delivered_at TEXT NOT NULL DEFAULT '',
    decided_at TEXT NOT NULL DEFAULT '',
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_cases_state ON cases(state);
CREATE INDEX IF NOT EXISTS idx_cases_client ON cases(client);

CREATE TABLE IF NOT EXISTS case_events (
    id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL REFERENCES cases(id),
    from_state TEXT,
    to_state TEXT NOT NULL,
    actor TEXT NOT NULL,
    actor_kind TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_case_events_case ON case_events(case_id);

CREATE TABLE IF NOT EXISTS gates (
    id TEXT PRIMARY KEY,
    gate_type TEXT NOT NULL,
    title TEXT NOT NULL,
    subject TEXT NOT NULL,
    requested_by TEXT NOT NULL,
    requested_by_kind TEXT NOT NULL,
    required_approvers TEXT NOT NULL DEFAULT '[]',
    evidence TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    decided_at TEXT,
    decision_note TEXT NOT NULL DEFAULT '',
    cost_usd REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_gates_status ON gates(status);

CREATE TABLE IF NOT EXISTS gate_decisions (
    id TEXT PRIMARY KEY,
    gate_id TEXT NOT NULL REFERENCES gates(id),
    approver TEXT NOT NULL,
    approver_kind TEXT NOT NULL,
    approved INTEGER NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gate_decisions_gate ON gate_decisions(gate_id);

CREATE TABLE IF NOT EXISTS audit_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    actor TEXT NOT NULL,
    actor_kind TEXT NOT NULL,
    action TEXT NOT NULL,
    subject TEXT NOT NULL,
    outcome TEXT NOT NULL,
    inputs TEXT NOT NULL DEFAULT '{}',
    details TEXT NOT NULL DEFAULT '{}',
    cost_usd REAL NOT NULL DEFAULT 0,
    prev_hash TEXT NOT NULL DEFAULT '',
    hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    tenant TEXT NOT NULL DEFAULT 'default'
);
CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_events(action);
CREATE INDEX IF NOT EXISTS idx_audit_actor ON audit_events(actor);

CREATE TRIGGER IF NOT EXISTS audit_events_no_update
BEFORE UPDATE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS audit_events_no_delete
BEFORE DELETE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit_events is append-only');
END;

CREATE TABLE IF NOT EXISTS budget_limits (
    scope TEXT NOT NULL,
    key TEXT NOT NULL,
    limit_usd REAL NOT NULL,
    period_start TEXT NOT NULL,
    period_end TEXT,
    PRIMARY KEY (scope, key)
);

CREATE TABLE IF NOT EXISTS plan_steps (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id),
    attempt INTEGER NOT NULL,
    agent TEXT NOT NULL,
    state TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    summary TEXT NOT NULL DEFAULT '',
    cost_usd REAL NOT NULL DEFAULT 0,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_plan_steps_task ON plan_steps(task_id, attempt);
CREATE INDEX IF NOT EXISTS idx_plan_steps_state ON plan_steps(state);

CREATE TABLE IF NOT EXISTS tool_calls (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    args_hash TEXT NOT NULL,
    state TEXT NOT NULL,
    result TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    finished_at TEXT,
    UNIQUE (task_id, tool_name, args_hash)
);

CREATE TABLE IF NOT EXISTS budget_periods (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    starts_at TEXT NOT NULL,
    ends_at TEXT NOT NULL,
    closed_at TEXT NOT NULL,
    closed_by TEXT NOT NULL,
    totals TEXT NOT NULL DEFAULT '{}',
    UNIQUE (project, starts_at)
);

CREATE TABLE IF NOT EXISTS spend_records (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    key TEXT NOT NULL,
    amount_usd REAL NOT NULL,
    agent TEXT NOT NULL,
    task_id TEXT,
    job_id TEXT,
    created_at TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_spend_scope ON spend_records(scope, key);

CREATE TABLE IF NOT EXISTS spend_reservations (
    id TEXT PRIMARY KEY,
    group_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    key TEXT NOT NULL,
    amount_usd REAL NOT NULL,
    agent TEXT NOT NULL,
    task_id TEXT,
    job_id TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reservations_scope ON spend_reservations(scope, key);
CREATE INDEX IF NOT EXISTS idx_reservations_group ON spend_reservations(group_id);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    agent TEXT NOT NULL,
    status TEXT NOT NULL,
    output TEXT NOT NULL DEFAULT '',
    artifacts TEXT NOT NULL DEFAULT '[]',
    cost_usd REAL NOT NULL DEFAULT 0,
    duration_s REAL NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    error TEXT,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_runs_task ON runs(task_id);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    record_count INTEGER NOT NULL DEFAULT 0,
    token_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    lineage TEXT NOT NULL DEFAULT '{}',
    stats TEXT NOT NULL DEFAULT '{}',
    released INTEGER NOT NULL DEFAULT 0,
    path TEXT NOT NULL DEFAULT '',
    parent_version TEXT,
    tenant TEXT NOT NULL DEFAULT 'default',
    acl TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS dataset_records (
    id TEXT NOT NULL,
    dataset_id TEXT NOT NULL REFERENCES datasets(id),
    record_key TEXT NOT NULL,
    payload TEXT NOT NULL,
    source_id TEXT NOT NULL,
    sensitivity TEXT NOT NULL DEFAULT 'internal',
    acl TEXT NOT NULL DEFAULT '[]',
    tokens INTEGER NOT NULL DEFAULT 0,
    split TEXT NOT NULL DEFAULT '',
    meta TEXT NOT NULL DEFAULT '{}',
    tenant TEXT NOT NULL DEFAULT 'default',
    PRIMARY KEY (dataset_id, id)
);
CREATE INDEX IF NOT EXISTS idx_dataset_records_dataset ON dataset_records(dataset_id);
CREATE INDEX IF NOT EXISTS idx_dataset_records_key
    ON dataset_records(dataset_id, record_key);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    dataset_ids TEXT NOT NULL DEFAULT '[]',
    config TEXT NOT NULL DEFAULT '{}',
    eval_report_id TEXT,
    status TEXT NOT NULL DEFAULT 'candidate',
    card TEXT NOT NULL DEFAULT '{}',
    path TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_models_name ON models(name);

CREATE TABLE IF NOT EXISTS eval_sets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    frozen INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    approved_by TEXT,
    content_hash TEXT NOT NULL DEFAULT '',
    path TEXT NOT NULL DEFAULT '',
    items TEXT NOT NULL DEFAULT '[]',
    artifact TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS eval_reports (
    id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    eval_set_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    metrics TEXT NOT NULL DEFAULT '{}',
    baseline_metrics TEXT NOT NULL DEFAULT '{}',
    checks TEXT NOT NULL DEFAULT '{}',
    passed INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    judged_by TEXT NOT NULL DEFAULT '',
    per_case TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS policy_decisions (
    id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    default_value TEXT NOT NULL,
    current_value TEXT NOT NULL,
    rationale TEXT NOT NULL DEFAULT '',
    decided_by TEXT,
    decided_at TEXT,
    status TEXT NOT NULL DEFAULT 'undecided'
);

CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    body TEXT NOT NULL,
    signed_by TEXT NOT NULL,
    signed_at TEXT NOT NULL,
    subject TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    expected_file TEXT NOT NULL,
    expected_line INTEGER NOT NULL,
    dataset_id TEXT NOT NULL,
    filed_by TEXT NOT NULL,
    filed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS preference (
    id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    answer_a TEXT NOT NULL,
    answer_b TEXT NOT NULL,
    preferred TEXT NOT NULL,
    authored_by TEXT NOT NULL,
    dataset_id TEXT NOT NULL DEFAULT '',
    filed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS project_brief (
    id TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_by TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    severity TEXT NOT NULL,
    subject TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    details TEXT NOT NULL DEFAULT '{}',
    acknowledged INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_alerts_acknowledged ON alerts(acknowledged);

CREATE TABLE IF NOT EXISTS people (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    title TEXT NOT NULL,
    roles TEXT NOT NULL DEFAULT '',
    groups TEXT NOT NULL DEFAULT '',
    placeholder INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    external_id TEXT NOT NULL DEFAULT '',
    scim_managed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS source_tombstones (
    source_id TEXT PRIMARY KEY,
    reason TEXT NOT NULL,
    requested_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS accounts (
    person_id TEXT PRIMARY KEY REFERENCES people(id),
    password_hash TEXT NOT NULL,
    must_change_password INTEGER NOT NULL DEFAULT 1,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until REAL NOT NULL DEFAULT 0,
    disabled INTEGER NOT NULL DEFAULT 0,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    rotated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS external_identities (
    issuer TEXT NOT NULL,
    subject TEXT NOT NULL,
    person_id TEXT NOT NULL REFERENCES people(id),
    email TEXT NOT NULL DEFAULT '',
    linked_at TEXT NOT NULL,
    linked_by TEXT NOT NULL,
    PRIMARY KEY (issuer, subject)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_external_identities_person
    ON external_identities(issuer, person_id);

CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES people(id),
    csrf_token TEXT NOT NULL,
    created_at REAL NOT NULL,
    last_seen REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_person ON sessions(person_id);

CREATE TABLE IF NOT EXISTS api_tokens (
    id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    person_id TEXT NOT NULL REFERENCES people(id),
    label TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    last_used_at TEXT,
    revoked INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS console_jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    requested_by TEXT NOT NULL,
    state TEXT NOT NULL,
    params TEXT NOT NULL DEFAULT '{}',
    result TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '',
    cost_cap_usd REAL NOT NULL DEFAULT 0,
    scheduler_job_id TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_console_jobs_state ON console_jobs(state);

CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    user_id TEXT NOT NULL,
    groups TEXT NOT NULL DEFAULT '[]',
    endpoint TEXT NOT NULL,
    model_id TEXT NOT NULL DEFAULT '',
    question TEXT NOT NULL DEFAULT '',
    answer TEXT NOT NULL DEFAULT '',
    citations TEXT NOT NULL DEFAULT '[]',
    retrieved TEXT NOT NULL DEFAULT '[]',
    acl TEXT NOT NULL DEFAULT '[]',
    sensitivity TEXT NOT NULL DEFAULT 'internal',
    latency_ms REAL NOT NULL DEFAULT 0,
    status_code INTEGER NOT NULL DEFAULT 0,
    failure TEXT NOT NULL DEFAULT '',
    redactions TEXT NOT NULL DEFAULT '{}',
    expires_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at);
CREATE INDEX IF NOT EXISTS idx_traces_failure ON traces(failure);

CREATE TABLE IF NOT EXISTS trace_quarantine (
    trace_id TEXT PRIMARY KEY,
    proposed_by TEXT NOT NULL,
    proposed_at TEXT NOT NULL,
    cleared_by TEXT,
    cleared_at TEXT
);

CREATE TABLE IF NOT EXISTS data_sources (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    path TEXT NOT NULL,
    kind TEXT NOT NULL,
    acl TEXT NOT NULL DEFAULT '[]',
    sensitivity TEXT NOT NULL,
    scan TEXT NOT NULL DEFAULT '{}',
    purpose TEXT NOT NULL DEFAULT '',
    requested_by TEXT NOT NULL,
    gate_id TEXT,
    dataset_id TEXT,
    legal_status TEXT NOT NULL DEFAULT '',
    license_name TEXT NOT NULL DEFAULT '',
    license_url TEXT NOT NULL DEFAULT '',
    license_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    tenant TEXT NOT NULL DEFAULT 'default'
);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db(conn: Any) -> None:
    """Create or migrate the schema on whichever database this is.

    The server path applies the generated schema statement by statement and stops
    there: it has no history to migrate, because a server install is created from
    this schema rather than from an older sqlite file.
    """
    if not getattr(conn, "is_sqlite", True):
        _init_db_server(conn)
        return
    conn.executescript(SCHEMA)
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(dataset_records)").fetchall()}
    if "split" not in columns:
        conn.execute("ALTER TABLE dataset_records ADD COLUMN split TEXT NOT NULL DEFAULT ''")
    keys = [
        row["name"]
        for row in conn.execute("PRAGMA table_info(dataset_records)").fetchall()
        if row["pk"]
    ]
    if keys == ["id"]:
        # Record ids come from the record, so rebuilding a corpus offers the same
        # ids again. With the id as the whole key, that insert replaced the older
        # version's rows and moved them to the new version: a released dataset
        # read as empty while still claiming its record count.
        conn.executescript(
            """
            CREATE TABLE dataset_records_by_version (
                id TEXT NOT NULL,
                dataset_id TEXT NOT NULL REFERENCES datasets(id),
                record_key TEXT NOT NULL,
                payload TEXT NOT NULL,
                source_id TEXT NOT NULL,
                sensitivity TEXT NOT NULL DEFAULT 'internal',
                acl TEXT NOT NULL DEFAULT '[]',
                tokens INTEGER NOT NULL DEFAULT 0,
                split TEXT NOT NULL DEFAULT '',
                meta TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (dataset_id, id)
            );
            INSERT INTO dataset_records_by_version
                (id, dataset_id, record_key, payload, source_id, sensitivity, acl, tokens,
                 split, meta)
                SELECT id, dataset_id, record_key, payload, source_id, sensitivity, acl, tokens,
                       split, meta FROM dataset_records;
            DROP TABLE dataset_records;
            ALTER TABLE dataset_records_by_version RENAME TO dataset_records;
            CREATE INDEX IF NOT EXISTS idx_dataset_records_dataset
                ON dataset_records(dataset_id);
            CREATE INDEX IF NOT EXISTS idx_dataset_records_key
                ON dataset_records(dataset_id, record_key);
            """
        )
    # Tenancy was added after the tables existed, and a row written before it
    # belongs to the install's own tenant, which is what "default" names.
    for table in ("dataset_records", "datasets", "data_sources"):
        present = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        if "tenant" not in present:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN tenant TEXT NOT NULL DEFAULT 'default'")
    dataset_columns = {row["name"] for row in conn.execute("PRAGMA table_info(datasets)")}
    if "acl" not in dataset_columns:
        conn.execute("ALTER TABLE datasets ADD COLUMN acl TEXT NOT NULL DEFAULT '[]'")
    token_columns = {
        row["name"] for row in conn.execute("PRAGMA table_info(api_tokens)").fetchall()
    }
    if "expires_at" not in token_columns:
        conn.execute("ALTER TABLE api_tokens ADD COLUMN expires_at TEXT NOT NULL DEFAULT ''")
    person_columns = {row["name"] for row in conn.execute("PRAGMA table_info(people)").fetchall()}
    if "external_id" not in person_columns:
        conn.execute("ALTER TABLE people ADD COLUMN external_id TEXT NOT NULL DEFAULT ''")
    if "scim_managed" not in person_columns:
        conn.execute("ALTER TABLE people ADD COLUMN scim_managed INTEGER NOT NULL DEFAULT 0")
    # Created after the column work: on an install from before this slice the
    # schema script runs first, and an index over a column that does not exist
    # yet is an error rather than something IF NOT EXISTS would skip.
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_people_external_id"
        " ON people(external_id) WHERE external_id <> ''"
    )
    source_columns = {
        row["name"] for row in conn.execute("PRAGMA table_info(data_sources)").fetchall()
    }
    for name in ("legal_status", "license_name", "license_url", "license_note"):
        if name not in source_columns:
            conn.execute(f"ALTER TABLE data_sources ADD COLUMN {name} TEXT NOT NULL DEFAULT ''")
    report_columns = {
        row["name"] for row in conn.execute("PRAGMA table_info(eval_reports)").fetchall()
    }
    if "judged_by" not in report_columns:
        conn.execute("ALTER TABLE eval_reports ADD COLUMN judged_by TEXT NOT NULL DEFAULT ''")
    if "per_case" not in report_columns:
        conn.execute("ALTER TABLE eval_reports ADD COLUMN per_case TEXT NOT NULL DEFAULT '{}'")
    eval_columns = {row["name"] for row in conn.execute("PRAGMA table_info(eval_sets)").fetchall()}
    if "artifact" not in eval_columns:
        conn.execute("ALTER TABLE eval_sets ADD COLUMN artifact TEXT NOT NULL DEFAULT '{}'")
    unique_decision = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'uq_gate_decisions_approver'"
    ).fetchone()
    if unique_decision is None:
        # The oldest row is the first decision; a duplicate is a race that
        # arrived after it and never counted towards the gate in its own right.
        conn.execute(
            "DELETE FROM gate_decisions WHERE rowid NOT IN "
            "(SELECT MIN(rowid) FROM gate_decisions GROUP BY gate_id, approver)"
        )
        conn.execute(
            "CREATE UNIQUE INDEX uq_gate_decisions_approver ON gate_decisions(gate_id, approver)"
        )
    conn.execute(
        "INSERT INTO schema_meta(key, value) VALUES('version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (str(SCHEMA_VERSION),),
    )


def _init_db_server(conn: Any) -> None:
    for statement in split_statements(postgres_schema(SCHEMA)):
        conn.execute(statement)
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_people_external_id"
        " ON people(external_id) WHERE external_id <> ''"
    )
    conn.execute(
        "INSERT INTO schema_meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        ("version", str(SCHEMA_VERSION)),
    )


@contextmanager
def transaction(conn: Any) -> Iterator[Any]:
    # IMMEDIATE takes sqlite's write lock up front; a server takes it on the first
    # write instead, which is the same guarantee without a lock nobody else needs.
    conn.execute("BEGIN" if not getattr(conn, "is_sqlite", True) else "BEGIN IMMEDIATE")
    try:
        yield conn
    except Exception:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")
