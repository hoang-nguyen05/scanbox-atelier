"""Các component tương tác trực tiếp (Canvas ROI/4 góc, Kéo trượt Trước/Sau, Copy/In nhãn A6/Âm báo)."""
from .before_after import render_before_after
from .parcel_canvas import render_parcel_canvas
from .slip_actions import render_batch_print_button, render_beep_trigger, render_slip_actions

__all__ = [
    "render_parcel_canvas",
    "render_before_after",
    "render_slip_actions",
    "render_batch_print_button",
    "render_beep_trigger",
]
