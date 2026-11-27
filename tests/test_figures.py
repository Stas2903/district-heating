import numpy as np

from heatnet import figures


def _rec(tier, action, name):
    return {"original_tier": tier, "action": action, "interval": [10, 20], "image": name}


def test_panel_choice_prefers_a_demoted_tier2_then_a_promoted_tier3_then_the_first():
    first = _rec(3, "unchanged", "a")
    promoted = _rec(3, "promoted", "b")
    demoted = _rec(2, "demoted", "c")
    later_demoted = _rec(2, "demoted", "d")
    assert figures.choose_panel([first, promoted, demoted, later_demoted]) is demoted
    assert figures.choose_panel([first, _rec(2, "unchanged", "e"), promoted]) is promoted
    assert figures.choose_panel([first, _rec(2, "unchanged", "e")]) is first
    assert figures.choose_panel([]) is None


def test_copy_panel_writes_a_titled_png_and_leaves_the_input_alone(tmp_path):
    import matplotlib.pyplot as plt

    src = tmp_path / "panel.png"
    plt.imsave(src, np.ones((60, 120, 3)))
    before = src.read_bytes()
    out = tmp_path / "fig" / "arbiter_panel.png"
    assert figures.copy_panel([_rec(2, "demoted", str(src))], str(out)) == str(out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.read_bytes() != before
    assert src.read_bytes() == before
    assert figures.copy_panel([], str(tmp_path / "none.png")) is None and not (tmp_path / "none.png").exists()


def test_copy_panel_title_says_synthetic_and_keeps_the_image_upright(tmp_path, monkeypatch):
    import matplotlib.figure
    import matplotlib.pyplot as plt

    titles = []
    real_suptitle = matplotlib.figure.Figure.suptitle
    monkeypatch.setattr(matplotlib.figure.Figure, "suptitle",
                        lambda self, text, **kw: (titles.append(text), real_suptitle(self, text, **kw))[1])
    src = tmp_path / "panel.png"
    image = np.zeros((60, 120, 3))
    image[:30, :, 0] = 1.0  # top half red
    image[30:, :, 2] = 1.0  # bottom half blue
    plt.imsave(src, image)
    out = tmp_path / "arbiter_panel.png"
    figures.copy_panel([_rec(2, "demoted", str(src))], str(out))

    assert titles == ["Synthetic data: arbiter input for tier-2 interval [10, 20], sent to review"]
    saved = plt.imread(out)[:, :, :3]
    assert saved.shape[0] > 60 and saved.shape[1] == 120  # a title band was added above the image
    top_of_image, bottom = saved[saved.shape[0] - 55, 60], saved[-3, 60]
    assert top_of_image[0] > 0.9 and top_of_image[2] < 0.1  # red stays on top
    assert bottom[2] > 0.9 and bottom[0] < 0.1  # blue stays at the bottom
