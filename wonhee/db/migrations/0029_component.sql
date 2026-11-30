-- The reel library (spec 2026-11-29 › 3.2): memes, sounds, reactions and b-roll kept as parts with the moment that
-- matters (the anchor), so a format can say "cut to the arms-up man on the drop" without re-measuring each time.
-- Files live under data/library/<kind>/; third-party media never goes in git.
CREATE TABLE component (
  name        TEXT PRIMARY KEY,
  kind        TEXT NOT NULL CHECK(kind IN ('meme','sound','reaction','broll','own')),
  path        TEXT NOT NULL,
  sha256      TEXT NOT NULL,
  duration    REAL,
  anchor_name TEXT,                 -- 'drop', 'cut', 'snap', ... (what the moment is)
  anchor_t    REAL,                 -- seconds from the file's start
  audio_role  TEXT NOT NULL DEFAULT 'keep' CHECK(audio_role IN ('keep','replace','mute')),
  tags        TEXT NOT NULL DEFAULT '',
  credit      TEXT,
  source_url  TEXT,
  notes       TEXT NOT NULL DEFAULT '',
  atlas_json  TEXT,
  added_at    TEXT NOT NULL
) STRICT;
