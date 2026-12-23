import os

import pytest

from src import cropper


class FakeImage:
    def __init__(self, size=(800, 1000), box=None):
        self.size, self.box = size, box

    def crop(self, box):
        left, top, right, bottom = box
        return FakeImage((right - left, bottom - top), box)

    def save(self, path):
        with open(path, "wb") as handle:
            handle.write(b"x")


def test_zone_fractions_match_the_spec():
    assert cropper.ZONES == {"header": (0.0, 0.35), "line_items": (0.25, 0.75), "footer": (0.60, 1.0)}


def test_zone_boxes_without_padding():
    assert cropper.zone_box(800, 1000, "header", 0) == (0, 0, 800, 350)
    assert cropper.zone_box(800, 1000, "line_items", 0) == (0, 250, 800, 750)
    assert cropper.zone_box(800, 1000, "footer", 0) == (0, 600, 800, 1000)


def test_padding_extends_and_is_clamped_to_the_page():
    assert cropper.zone_box(800, 1000, "header", 0.03) == (0, 0, 800, 380)
    assert cropper.zone_box(800, 1000, "line_items", 0.03) == (0, 220, 800, 780)
    assert cropper.zone_box(800, 1000, "footer", 0.03) == (0, 570, 800, 1000)
    assert cropper.zone_box(800, 1000, "footer", 0.2)[1] == 400


def test_zones_overlap():
    header = cropper.zone_box(1, 1000, "header", 0)
    items = cropper.zone_box(1, 1000, "line_items", 0)
    footer = cropper.zone_box(1, 1000, "footer", 0)
    assert header[3] > items[1] and items[3] > footer[1]


def test_page_zone_and_unknown_zone():
    assert cropper.zone_box(640, 480, "page") == (0, 0, 640, 480)
    with pytest.raises(ValueError):
        cropper.zone_box(640, 480, "sidebar")


def test_crop_zone_crops_enhances_and_saves_proof(tmp_path):
    calls = []

    def enhance_stub(img):
        calls.append(img.box)
        return img, "stub"

    out = str(tmp_path / "doc" / "qty_line_items.png")
    crop, saved = cropper.crop_zone(FakeImage(), "line_items", 0.03, out, enhance_fn=enhance_stub)
    assert crop.box == (0, 220, 800, 780) and calls == [(0, 220, 800, 780)]
    assert saved == out and os.path.exists(out)


def test_crop_zone_without_out_path_saves_nothing():
    _, saved = cropper.crop_zone(FakeImage(), "header", 0.03, None, enhance_fn=lambda i: (i, "stub"))
    assert saved is None


def test_open_image_rejects_none():
    with pytest.raises(ValueError):
        cropper.open_image(None)


# ---- real image processing: needs Pillow (not installable in the build sandbox)


def _text_lines_image(angle=0.0):
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")
    img = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(img)
    for y in range(40, 360, 40):
        draw.rectangle([40, y, 560, y + 12], fill="black")
    return img.rotate(angle, resample=Image.BILINEAR, fillcolor=(255, 255, 255)) if angle else img


def test_skew_estimate_is_near_zero_for_straight_text_and_recovers_a_tilt():
    assert cropper.estimate_skew_degrees(_text_lines_image(0.0)) == 0.0
    estimate = cropper.estimate_skew_degrees(_text_lines_image(4.0))
    assert abs(estimate + 4.0) <= 1.0  # rotating back by about -4 degrees straightens it


def test_enhance_returns_image_and_method():
    img, method = cropper.enhance(_text_lines_image(3.0))
    assert method in ("deskew+clahe-cv2", "deskew+autocontrast")
    assert img.size[0] > 0


def test_crop_zone_real_image_saves_png(tmp_path):
    img = _text_lines_image()
    crop, saved = cropper.crop_zone(img, "footer", 0.03, str(tmp_path / "f.png"))
    assert os.path.getsize(saved) > 0 and crop.size[0] == 600


def test_pixels_prefers_get_flattened_data_and_falls_back_to_getdata():
    class New:
        def get_flattened_data(self):
            return (1, 2, 3)

        def getdata(self):
            raise AssertionError("deprecated getdata must not be used when get_flattened_data exists")

    class Old:
        def getdata(self):
            return [4, 5]

    assert cropper._pixels(New()) == [1, 2, 3]
    assert cropper._pixels(Old()) == [4, 5]
