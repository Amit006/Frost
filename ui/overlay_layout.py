def choose_smaller_screen(screens):
    """Choose the physical monitor with the smallest available area."""
    if not screens:
        return None
    return min(
        screens,
        key=lambda screen: (
            screen.availableGeometry().width()
            * screen.availableGeometry().height()
        ),
    )


def bottom_right_position(screen, width: int, height: int, margin: int = 30):
    geometry = screen.availableGeometry()
    x = geometry.right() - width - margin
    y = geometry.bottom() - height - margin
    return x, y
