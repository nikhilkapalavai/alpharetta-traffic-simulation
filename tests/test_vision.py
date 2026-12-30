import numpy as np
import torch
from PIL import Image

from ga400.cameras import CAMERAS, MAX_CAMERAS, is_placeholder
from ga400.teacher import iou
from ga400.vision import RoadCount


def test_placeholder_card_is_recognized():
    card = np.zeros((253, 450, 3), np.uint8)
    card[110:140, 170:280] = 255
    assert is_placeholder(Image.fromarray(card))
    assert not is_placeholder(Image.fromarray(np.full((253, 450, 3), 70, np.uint8)))


def test_camera_list_respects_the_rate_limit():
    assert len(CAMERAS) <= MAX_CAMERAS


def test_network_counts_are_positive_and_sum_the_map():
    m = RoadCount().eval()
    x, c = torch.rand(2, 3, 126, 224), torch.tensor([0, 3])
    with torch.inference_mode():
        y = m(x, c)
        assert (y >= 0).all() and y.shape == (2,)
        torch.testing.assert_close(y, m.density(x, c).sum(dim=(1, 2, 3)))


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
