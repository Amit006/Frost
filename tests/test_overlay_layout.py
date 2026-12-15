from ui.overlay_layout import bottom_right_position, choose_smaller_screen


class FakeGeometry:
    def __init__(self, left, top, right, bottom):
        self._left = left
        self._top = top
        self._right = right
        self._bottom = bottom

    def width(self):
        return self._right - self._left

    def height(self):
        return self._bottom - self._top

    def right(self):
        return self._right

    def bottom(self):
        return self._bottom


class FakeScreen:
    def __init__(self, left, top, right, bottom):
        self._geometry = FakeGeometry(left, top, right, bottom)

    def availableGeometry(self):
        return self._geometry


def test_choose_smaller_screen_uses_available_area():
    small = FakeScreen(0, 0, 1366, 768)
    large = FakeScreen(1366, 0, 3926, 1080)

    assert choose_smaller_screen([large, small]) is small


def test_choose_smaller_screen_handles_no_screens():
    assert choose_smaller_screen([]) is None


def test_bottom_right_position_accounts_for_margin():
    screen = FakeScreen(0, 0, 1366, 768)

    assert bottom_right_position(screen, 136, 136, 30) == (1200, 602)
