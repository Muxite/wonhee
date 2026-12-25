"""Build the four "here we go" hackathon-transfer posters (AUT-461/AUT-468) from the hackathon_poster
template alone -- every layout number lives in `wonhee/edit/compose_templates/hackathon_poster.json`
(and `source/vectors/render_vectors3.py` for the two logo decorations); this script only supplies
photo paths, the per-poster text, and the handful of slot overrides a different photo genuinely needs
(bg_box/logo_box, since the two posters' source crops and logo assets have different native sizes).

Usage: uv run python scripts/here_we_go_poster.py <project-dir> <out-dir>
  <project-dir>  the folder with source/{sky.jpg,peace1.jpg,deer.png}, source/vectors/{bear.png,
                 htn_logo.png} (run render_vectors3.py first if missing), and fonts/ -- not committed,
                 private photos (data/projects/2026-12-25-here-we-go on jifan)
  <out-dir>      where the four poster JPEGs and the unrelated-example pair land

Memory: the cutout model (birefnet-lite) peaks ~7.8GB CPU RSS on a cache MISS; a HIT (the normal case,
since the same subject photo is reused across all four posters) is ~0.2GB. Run once uncached first
(warms the cache under capped 9, needs ~15GB free) with --warm-cutout, then every poster render stays
under 4GB. No photos, logos or private paths go in git; this script takes them as arguments.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageOps
from wonhee.config import Settings
from wonhee.edit import compose as C

CTA = "Going too? DM me"


def inputs(project_dir: Path):
    src = project_dir / "source"
    peace1_c = Image.open(src / "peace1.jpg").crop((2650, 2150, 2650 + 1100, 2150 + 1100))
    sky = ImageOps.exif_transpose(Image.open(src / "sky.jpg"))
    d_sky = sky.crop((0, 0, 1160, min(1500, sky.height)))
    d_city = sky.crop((8, 400, 8 + 2000, min(400 + 2700, sky.height)))
    htn_logo = Image.open(src / "vectors" / "htn_logo.png")
    bear = Image.open(src / "vectors" / "bear.png")
    return peace1_c, d_sky, d_city, htn_logo, bear


def jobs(peace1_c, d_sky, d_city, htn_logo, bear):
    """(name, slots, [photo inputs for bg_photo=0, logo=2 ...]) for all four posters.

    bg_box/logo_box are the only per-poster overrides the template's own defaults don't already cover
    (they're the Hack the North numbers) -- both are literal page px ({"px": [x0,y0,x1,y1]}), same as
    every other box in the template, shifted by page_offset_y for the story size.
    """
    # photo inputs are [bg_photo, subject, logo] for every job below -- bg_photo=0, subject=1, logo=2
    out = []
    for size, (canvas_h, o) in {"post": (1350, 0), "story": (1920, 300)}.items():
        out.append((f"hack_the_north_{size}", dict(
            canvas_h=canvas_h, page_offset_y=o, bg_photo=0, subject=1, logo=2,
            bg_box={"px": [0, 0, 1080, 1397]} if size == "post" else {"px": [-185, 0, 1265, 1875]},
            subtitle="Muk to Hack the North", cta=CTA,
        ), [d_sky, peace1_c, htn_logo]))
        out.append((f"hack_canada_{size}", dict(
            canvas_h=canvas_h, page_offset_y=o, bg_photo=0, subject=1, logo=2,
            bg_box={"px": [0, -300, 1080, 1158]} if size == "post" else {"px": [0, 0, 1080, 1458]},
            bg_effect_params={"cols": 270, "colors": "#e0edfd,#608eec", "algo": "bayer8",
                               "contrast": 1.5, "gamma": 1.3, "bright": 0.08, "local": 0.35},
            logo_box={"px": [0, 0, 1080, 700]},
            subtitle="Muk to Hack Canada", date="Jan 8\u201310", cta=CTA,
        ), [d_city, peace1_c, bear]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--only", help="render only this poster name (for one-process-per-poster under a memory cap)")
    ap.add_argument("--warm-cutout", action="store_true", help="only run the cutout once to warm the cache, don't render")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings()
    models = settings.home / "models"
    cache = settings.home / "cache" / "matte"
    mask_fn = C.cached_mask_fn(models, cache, kind="birefnet-lite")

    peace1_c, d_sky, d_city, htn_logo, bear = inputs(args.project_dir)
    if args.warm_cutout:
        mask_fn(peace1_c.convert("RGB"))
        print("cutout cache warmed")
        return

    for name, slots, photos in jobs(peace1_c, d_sky, d_city, htn_logo, bear):
        if args.only and name != args.only:
            continue
        layout = C.load_template("hackathon_poster", slots)
        img, notes = C.render_ex(layout, photos, seed=0, mask_fn=mask_fn)
        img.convert("RGB").save(args.out_dir / f"{name}.jpg", quality=92)
        print(name, "adjusted:", notes.adjusted)


if __name__ == "__main__":
    main()
