-- Part B, Task 1: the relational schema for data/care.db.
-- Every table has a primary key; foreign keys link subscribers -> plans, tickets -> subscribers/agents,
-- monthly_usage -> subscribers. Foreign keys are only enforced when a connection runs PRAGMA foreign_keys = ON.

CREATE TABLE plans (
    plan_id            TEXT    NOT NULL PRIMARY KEY,
    plan_name          TEXT    NOT NULL UNIQUE,
    line               TEXT    NOT NULL,
    monthly_price_inr  INTEGER NOT NULL,
    data_cap_gb        INTEGER NOT NULL
);

CREATE TABLE subscribers (
    subscriber_id             TEXT    NOT NULL PRIMARY KEY,
    name                      TEXT    NOT NULL,
    phone                     TEXT    NOT NULL UNIQUE,
    city                      TEXT    NOT NULL,
    country                   TEXT    NOT NULL DEFAULT 'India',
    plan_id                   TEXT    NOT NULL REFERENCES plans (plan_id),
    contract                  TEXT    NOT NULL,
    tenure_months             INTEGER NOT NULL,
    monthly_charges_inr       REAL    NOT NULL,
    support_calls_30d         INTEGER NOT NULL DEFAULT 0,
    autopay                   INTEGER NOT NULL,          -- 1 = Yes, 0 = No
    signup_date               TEXT,                      -- NULL when the raw date could not be read
    cancellation_reason       TEXT,                      -- NULL when the subscriber did not cancel
    retention_offer_declined  INTEGER NOT NULL,
    churned                   INTEGER NOT NULL
);

CREATE TABLE agents (
    agent_id      TEXT NOT NULL PRIMARY KEY,
    agent_name    TEXT NOT NULL,
    city          TEXT NOT NULL,
    hours_before  REAL NOT NULL,
    hours_after   REAL NOT NULL
);

CREATE TABLE tickets (
    ticket_id         TEXT NOT NULL PRIMARY KEY,
    subscriber_id     TEXT NOT NULL REFERENCES subscribers (subscriber_id),
    created_at        TEXT NOT NULL,
    category          TEXT NOT NULL,
    channel           TEXT NOT NULL,
    priority          TEXT NOT NULL,
    city              TEXT NOT NULL,
    agent_id          TEXT NOT NULL REFERENCES agents (agent_id),
    resolution_hours  REAL,                              -- NULL while the ticket is still open
    text              TEXT NOT NULL
);

CREATE TABLE monthly_usage (
    subscriber_id  TEXT NOT NULL REFERENCES subscribers (subscriber_id),
    month          TEXT NOT NULL,
    data_gb        REAL NOT NULL,
    PRIMARY KEY (subscriber_id, month)
);
