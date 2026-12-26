-- One database ran a different migration 30 (DESIGN drift D32), so 0030_pop_flags never reached it. A no-op elsewhere.
INSERT INTO flag_code(code, meaning) VALUES
  ('POP_WORD_MISSING', 'a word_pops cue names a keyword that is not in the subtitles (or not that many times); its pops were skipped'),
  ('POPS_SNAPPED', 'word_pops moved a first pop or a clear onto a nearby jump cut (to hide the cut); listed so a reviewer can check it')
ON CONFLICT(code) DO NOTHING;
