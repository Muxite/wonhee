"""Review packet: frames at timeline events, the loop pair, and the markdown that goes with the draft."""
import json
import subprocess

from wonhee.review import packet as pk


def _clip(path, secs=3.0):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=1080x1920:r=30:d={secs}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def test_events_follow_the_timeline_and_end_on_the_loop_pair(tmp_path):
    v = tmp_path / "d.mp4"
    v.with_name("d.resolved.json").write_text(json.dumps({
        "video": [{"at": 0}, {"at": 1.5}], "images": [],
        "text": [{"text": "when bro calls me twin", "at": 0.0, "until": 2.0}, {"text": "x", "at": 1.52, "until": 3}]}))
    ev = pk.events(v, 3.0)
    whys = [e.why for e in ev]
    assert ev[0].t == 0 and "start" in whys[0] and "text on" in whys[0]       # merged into the first frame
    assert any("cut to clip 1" in w and "text on: x" in w for w in whys)     # 1.5 and 1.57 share a frame
    assert any(w == "text off" for w in whys)
    assert "last frame" in whys[-1] and ev[-1].t > 2.9


def test_events_without_a_log_are_one_a_second_and_capped(tmp_path):
    ev = pk.events(tmp_path / "n.mp4", 40.0)
    assert len(ev) <= pk.MAX_FRAMES and ev[0].t == 0 and "last frame" in ev[-1].why


def test_packet_service_writes_sheet_and_markdown(tmp_path):
    from wonhee import service
    v = _clip(tmp_path / "p.mp4")
    msg = service.packet(v)
    md = (tmp_path / "p.packet.md").read_text()
    assert (tmp_path / "p.packet.png").exists() and msg.startswith("packet p.mp4")
    assert "## Checks" in md and "not run" in md and "## Reply" in md and "## Not checked" in md


def test_long_stretch_without_events_gets_mid_shot_frames(tmp_path):
    v = tmp_path / "q.mp4"
    v.with_name("q.resolved.json").write_text(json.dumps({"video": [{"at": 0}], "images": [], "text": []}))
    ev = pk.events(v, 12.0)
    assert sum(e.why == "mid-shot" for e in ev) >= 4
