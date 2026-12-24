ALTER TABLE experiences ADD COLUMN record_version INTEGER NOT NULL DEFAULT 1;
ALTER TABLE experiences ADD COLUMN sentinel INTEGER NOT NULL DEFAULT 0;
ALTER TABLE experiences ADD COLUMN sequence_json TEXT NOT NULL DEFAULT '[]';
CREATE INDEX experiences_by_signature ON experiences (task_signature);
