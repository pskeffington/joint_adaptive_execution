CREATE TABLE experiences (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  experience_id TEXT NOT NULL UNIQUE,
  group_id TEXT NOT NULL,
  created_at TEXT NOT NULL,
  created_ts REAL NOT NULL,
  stage TEXT NOT NULL CHECK (stage IN ('offline', 'shadow', 'canary', 'production')),
  purpose TEXT NOT NULL,
  plan TEXT NOT NULL,
  ordinal INTEGER NOT NULL,
  task_id TEXT NOT NULL,
  task_signature TEXT NOT NULL,
  workload_class TEXT NOT NULL,
  policy_version INTEGER NOT NULL,
  candidate_version INTEGER,
  arm_id TEXT NOT NULL,
  arm_sha256 TEXT NOT NULL,
  propensity REAL NOT NULL CHECK (propensity > 0 AND propensity <= 1),
  eligible_json TEXT NOT NULL,
  features_json TEXT NOT NULL,
  feature_version TEXT NOT NULL,
  quality_signal TEXT NOT NULL CHECK (quality_signal IN ('semantic', 'structural', 'none')),
  quality REAL CHECK (quality IS NULL OR (quality >= 0 AND quality <= 1)),
  passed INTEGER NOT NULL,
  first_passed INTEGER NOT NULL,
  error_class TEXT,
  reward REAL CHECK (reward IS NULL OR (reward >= 0 AND reward <= 1)),
  quality_balance REAL,
  metrics_json TEXT NOT NULL,
  trajectory_json TEXT NOT NULL,
  prev_hash TEXT NOT NULL,
  record_hash TEXT NOT NULL
);
CREATE INDEX experiences_by_group ON experiences (group_id);

CREATE TABLE chain_anchor (
  anchor_id INTEGER PRIMARY KEY CHECK (anchor_id = 1),
  seq INTEGER NOT NULL,
  record_hash TEXT NOT NULL
);

CREATE TABLE feedback (
  experience_id TEXT NOT NULL REFERENCES experiences(experience_id) ON DELETE CASCADE,
  source TEXT NOT NULL,
  value REAL NOT NULL CHECK (value >= 0 AND value <= 1),
  created_at TEXT NOT NULL,
  PRIMARY KEY (experience_id, source)
);

CREATE TABLE policies (
  version INTEGER PRIMARY KEY,
  parent_version INTEGER REFERENCES policies(version),
  kind TEXT NOT NULL CHECK (kind IN ('fixed', 'contextual')),
  status TEXT NOT NULL CHECK (status IN ('shadow', 'canary', 'active', 'retired', 'rejected', 'quarantined', 'incompatible')),
  looks_done INTEGER NOT NULL DEFAULT 0,
  certificate_json TEXT NOT NULL DEFAULT '{}',
  body_json TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  reason TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX one_active_policy ON policies (status) WHERE status = 'active';
CREATE UNIQUE INDEX one_shadow_policy ON policies (status) WHERE status = 'shadow';
CREATE UNIQUE INDEX one_canary_policy ON policies (status) WHERE status = 'canary';

CREATE TABLE controller_state (
  state_id INTEGER PRIMARY KEY CHECK (state_id = 1),
  body_json TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE review_queue (
  experience_id TEXT PRIMARY KEY REFERENCES experiences(experience_id) ON DELETE CASCADE,
  task_id TEXT NOT NULL,
  objective TEXT NOT NULL,
  output TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE policy_events (
  event_id INTEGER PRIMARY KEY AUTOINCREMENT,
  version INTEGER NOT NULL REFERENCES policies(version),
  event TEXT NOT NULL,
  detail_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE lessons (
  lesson_id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_signature TEXT NOT NULL,
  text TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE (task_signature, text)
);

CREATE TABLE recovery_stats (
  error_class TEXT NOT NULL,
  arm_id TEXT NOT NULL,
  successes INTEGER NOT NULL,
  failures INTEGER NOT NULL,
  PRIMARY KEY (error_class, arm_id)
);

CREATE TABLE tool_stats (
  capability TEXT NOT NULL,
  tool TEXT NOT NULL,
  successes INTEGER NOT NULL,
  failures INTEGER NOT NULL,
  PRIMARY KEY (capability, tool)
);
