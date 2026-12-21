// VeriFur Kindness database schema. Postgres (Neon in production, PGlite locally and in tests).
// Kept as a TypeScript string so it is bundled with the serverless function.
export const SCHEMA = `

create table if not exists challenges (
  id text primary key,
  name text not null,
  sponsor_name text not null,
  sponsor_blurb text not null,
  budget_rm numeric not null,
  start_date date not null,          -- day 0, Malaysia time
  end_date date not null
);

create table if not exists shelters (
  id text primary key,
  name text not null,
  state text not null,
  lat double precision not null,
  lng double precision not null,
  blurb text not null,
  qr_secret text not null            -- signs the QR codes printed at the shelter
);

create table if not exists pets (
  id text primary key,
  shelter_id text not null references shelters(id),
  name text not null,
  species text not null,
  age_text text not null,
  blurb text not null,
  colour text not null
);

create table if not exists accounts (
  id text primary key,
  email text unique,
  nickname text not null,
  shelter_id text references shelters(id),
  created_at timestamptz not null default now(),
  is_seed boolean not null default false,  -- simulated history loaded for the demo
  seed_label text,                          -- honest / attack type, seed only
  seed_traits text
);

create table if not exists devices (id text primary key, device_type text not null, first_seen timestamptz not null default now());
create table if not exists networks (id text primary key, net_type text not null);

create table if not exists actions (
  id text primary key,
  challenge_id text not null references challenges(id),
  account_id text not null references accounts(id),
  ts timestamptz not null,
  action_type text not null,
  device_id text not null,
  net_id text not null,
  shelter_id text,
  pet_id text,
  photo_hash text, photo_age_h double precision, exif_missing integer, pet_prob double precision,
  quiz_mean_ms double precision, quiz_sd_ms double precision, quiz_correct integer,
  qr_ok integer, distance_km double precision,
  thumb text, caption text,
  is_fraud integer
);
alter table actions add column if not exists photo_hash_mirror text;
alter table actions add column if not exists photo_embed text;
alter table actions add column if not exists photo_embed_mirror text;
create index if not exists actions_acct on actions(account_id, ts);
create index if not exists actions_chal on actions(challenge_id, ts);

create table if not exists opens (
  id text primary key,
  share_id text not null references actions(id),
  ts timestamptz not null,
  device_id text not null,
  net_id text not null
);
create index if not exists opens_share on opens(share_id);

create table if not exists login_codes (
  email text primary key,
  code_hash text not null,
  expires_at timestamptz not null,
  attempts integer not null default 0,
  sent_count integer not null default 1,
  window_start timestamptz not null default now()
);

-- One row per account per day, written when the day is settled (48 hours after it ends).
create table if not exists settlements (
  challenge_id text not null references challenges(id),
  account_id text not null references accounts(id),
  day integer not null,
  decided_at timestamptz not null default now(),
  score double precision not null,
  signals text not null,             -- JSON list of extreme signals
  amount_rm numeric not null,        -- what the rules allowed for the day (after the RM3 cap)
  decision text not null,            -- pay / hold / reject (the model's call)
  status text not null,              -- paid / held / rejected / appealed / approved / denied
  appeal_note text,
  reviewer_note text,
  reviewed_at timestamptz,
  primary key (challenge_id, account_id, day)
);

-- Money paid to shelters. Each paid account-day is split across the shelters its actions supported.
create table if not exists ledger (
  id text primary key,
  ts timestamptz not null default now(),
  challenge_id text not null references challenges(id),
  shelter_id text not null references shelters(id),
  account_id text references accounts(id),
  day integer,
  amount_rm numeric not null,
  kind text not null                 -- verified_payout
);
create index if not exists ledger_chal on ledger(challenge_id);

-- Staged release: money a shelter has earned (ledger) is released when the shelter posts a care-update photo of a
-- funded pet that passes the checks in shared/carecheck.ts, or that a person approves.
create table if not exists care_updates (
  id text primary key,
  challenge_id text not null references challenges(id),
  shelter_id text not null references shelters(id),
  pet_id text not null references pets(id),
  ts timestamptz not null default now(),
  photo_embed text, photo_embed_mirror text, pet_prob double precision,
  thumb text, caption text,
  copy_dist double precision, same_pet_dist double precision,
  status text not null,              -- released / review / approved / declined
  reason text not null,
  reviewer_note text, reviewed_at timestamptz
);
create index if not exists care_shelter on care_updates(challenge_id, shelter_id, ts);

create table if not exists releases (
  id text primary key,
  challenge_id text not null references challenges(id),
  shelter_id text not null references shelters(id),
  care_update_id text references care_updates(id),
  ts timestamptz not null default now(),
  amount_rm numeric not null
);
create index if not exists releases_chal on releases(challenge_id, shelter_id);
`;
