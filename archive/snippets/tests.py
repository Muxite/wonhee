# ---- from tests/test_vibe.py (poster node)
def test_poster_node(conn, settings, tmp_path):
    from wonhee.media import path_for
    photo = _write(tmp_path, "p.jpg", day())
    rid, _ = service.node_run(conn, settings, fake_deps(), "poster", {"image": str(photo)},
                              {"title": "Signal Shielding", "label1": "Hardware:", "value1": "foil", "body": "x " * 40})
    sha = service._step_out(conn, rid, "poster")["image"]
    im = cv2.imread(str(path_for(settings.media_dir, sha)))
    assert im.shape[:2] == (1350, 1080)
    assert im[30:110, 30:500].min() < 60  # dark title type top-left


