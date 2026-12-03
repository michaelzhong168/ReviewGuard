CREATE TABLE IF NOT EXISTS reviewguard_tasks (
    id uuid PRIMARY KEY,
    identity text UNIQUE NOT NULL,
    installation_id bigint NOT NULL,
    repository_id bigint NOT NULL,
    snapshot jsonb NOT NULL,
    state text NOT NULL DEFAULT 'queued',
    publication text NOT NULL DEFAULT 'preview',
    report jsonb,
    preview jsonb,
    error text,
    review_id bigint
);

CREATE TABLE IF NOT EXISTS reviewguard_deliveries (
    id uuid PRIMARY KEY,
    task_id uuid NOT NULL REFERENCES reviewguard_tasks(id)
);

CREATE TABLE IF NOT EXISTS reviewguard_outbox (
    task_id uuid PRIMARY KEY REFERENCES reviewguard_tasks(id),
    due_at timestamptz NOT NULL DEFAULT now()
);
