import numpy as np
import pandas as pd
import torch
from PIL import Image

from ga400.cameras import GAP_SECONDS, camera_table, is_placeholder
from ga400.teacher import iou
from ga400.vision import GRID, SIZE, RoadCount, augment, results, split, target


def test_placeholder_card_is_recognized():
    card = np.zeros((253, 450, 3), np.uint8)
    card[110:140, 170:280] = 255
    assert is_placeholder(Image.fromarray(card))
    assert not is_placeholder(Image.fromarray(np.full((253, 450, 3), 70, np.uint8)))


def test_logger_respects_the_rate_limit():
    assert 60 / GAP_SECONDS + 1 <= 10  # pictures plus one events call, per minute
    assert camera_table().index.is_unique


def test_every_labelled_vehicle_adds_one():
    g = target([[10, 40, 30, 60], [430, 230, 450, 253], [100, 100, 300, 200]], 450, 253)
    assert tuple(g.shape) == GRID
    assert abs(float(g.sum()) - 3) < 1e-4


def test_network_output_matches_the_label_grid():
    m = RoadCount().eval()
    x = torch.rand(2, 3, SIZE[1], SIZE[0])
    with torch.inference_mode():
        d = m.density(x)
        assert tuple(d.shape[1:]) == GRID and (d >= 0).all()
        torch.testing.assert_close(m(x), d.sum((1, 2)))


def test_flipping_keeps_the_count():
    x, g = torch.rand(4, 3, SIZE[1], SIZE[0]), torch.rand(4, *GRID)
    for _ in range(6):
        torch.testing.assert_close(augment(x, g)[1].sum((1, 2)), g.sum((1, 2)))


def test_held_out_cameras_never_appear_in_training():
    d = pd.DataFrame({"camera_id": np.repeat(np.arange(20), 10), "ts": pd.date_range("2026-12-30", periods=200, freq="min")})
    s = split(d)
    assert not set(d.camera_id[s == "new camera"]) & set(d.camera_id[s == "train"])
    assert d.ts[s == "new time"].min() > d.ts[s == "train"].max()


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0


def test_results_use_only_held_out_pictures():
    d = pd.DataFrame({"file": list("abcdef"), "camera_id": [1, 1, 2, 2, 3, 3], "count": [4, 6, 10, 12, 5, 5],
                      "roadcount": [0.0, 0.0, 11.0, 12.0, 5.0, 7.0], "split": ["train", "train", "new camera", "new camera", "new time", "new time"]})
    out = results(d, pd.DataFrame({"file": ["a", "c"], "count_by_eye": [99, 13]}))
    assert out["new camera"]["error"] == 0.5 and out["new time"]["error"] == 1.0
    assert out["counted by eye"]["pictures"] == 1 and out["counted by eye"]["error"] == 2.0 and out["counted by eye"]["detector_error"] == 3
