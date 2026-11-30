-- 001_init.sql
-- Schema for the three-cloud linear regression demo.
-- datasets: generative parameters for each synthetic dataset.
-- runs: one row per training run (hyperparameters, metrics, fitted weights).
-- predictions: one row per prediction served by the API.

create extension if not exists "pgcrypto";

create table if not exists datasets (
    id          uuid primary key default gen_random_uuid(),
    name        text not null,
    slope       double precision not null,
    intercept   double precision not null,
    noise       double precision not null,
    n_points    integer not null check (n_points >= 2),
    seed        integer not null default 42,
    created_at  timestamptz not null default now()
);

create table if not exists runs (
    id            uuid primary key default gen_random_uuid(),
    dataset_id    uuid not null references datasets (id) on delete cascade,
    lr            double precision not null,
    batch_size    integer not null,
    epochs        integer not null,
    mse           double precision,
    mae           double precision,
    r2            double precision,
    weights_json  jsonb,
    loss_history  jsonb not null default '[]'::jsonb,
    status        text not null default 'running'
                  check (status in ('running', 'complete', 'diverged', 'failed')),
    created_at    timestamptz not null default now()
);

create table if not exists predictions (
    id          uuid primary key default gen_random_uuid(),
    run_id      uuid not null references runs (id) on delete cascade,
    x           double precision not null,
    yhat        double precision not null,
    created_at  timestamptz not null default now()
);

create index if not exists runs_created_at_idx on runs (created_at desc);
create index if not exists predictions_run_id_idx on predictions (run_id);

-- Row level security: the browser-facing anon key may only read.
-- All writes go through the FastAPI service, which uses the service-role key
-- and therefore bypasses RLS.
alter table datasets enable row level security;
alter table runs enable row level security;
alter table predictions enable row level security;

create policy "anon can read datasets" on datasets for select using (true);
create policy "anon can read runs" on runs for select using (true);
create policy "anon can read predictions" on predictions for select using (true);
