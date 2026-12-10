import pytest

from scripts.record_demo import (
    MAX_WAIT_SECONDS,
    MIN_WAIT_SECONDS,
    STEPS,
    gif_filter,
    plan_segments,
    segment_filter,
)


def step(typing, submitted, answered, end, caption="English"):
    return {
        "caption": caption,
        "typing": typing,
        "submitted": submitted,
        "answered": answered,
        "end": end,
    }


def test_waiting_is_sped_up_to_reach_the_target_length():
    # Typing 3 s + answer 7 s kept per step; waits of 12 s are shortened.
    steps = [step(0, 3, 15, 22), step(30, 33, 45, 52)]

    plan = plan_segments(steps, target_seconds=30, fixed_seconds=4)

    # (30 - 4 - 20) / 2 = 3 s of waiting per step, 4× faster.
    assert [segment["speed"] for segment in plan] == [4.0, 4.0]
    assert sum(segment["duration"] for segment in plan) + 4 == pytest.approx(30)


def test_short_waits_are_kept_and_long_ones_are_capped():
    steps = [step(0, 3, 3.5, 10), step(20, 23, 83, 90)]

    plan = plan_segments(steps, target_seconds=200, fixed_seconds=0)

    assert plan[0]["speed"] == 1.0
    assert plan[0]["duration"] == pytest.approx(10)
    assert plan[1]["speed"] == pytest.approx(60 / MAX_WAIT_SECONDS)


def test_wait_never_drops_below_the_minimum():
    plan = plan_segments([step(0, 30, 50, 80)], target_seconds=10, fixed_seconds=0)

    assert plan[0]["speed"] == pytest.approx(20 / MIN_WAIT_SECONDS)


def test_segment_filter_cuts_three_parts_and_overlays_the_caption():
    segment = {**step(1.5, 4.0, 16.0, 23.0), "speed": 4.0}

    graph = segment_filter(segment)

    assert "trim=start=1.5:end=4.0" in graph
    assert "trim=start=4.0:end=16.0,setpts=(PTS-STARTPTS)/4.0" in graph
    assert "trim=start=16.0:end=23.0" in graph
    assert graph.endswith("overlay=0:0:shortest=1,format=yuv420p[out]")


def test_gif_filter_scales_and_builds_a_palette():
    graph = gif_filter(640, 8)
    assert "fps=8,scale=640:-1" in graph
    assert "palettegen" in graph and "paletteuse" in graph


def test_steps_cover_the_five_demo_cases():
    assert [s["caption"] for s in STEPS] == [
        "English",
        "Deutsch",
        "العربية",
        "Out of scope → declined",
        "Injection → blocked",
    ]
    assert sum(bool(s.get("show_citation")) for s in STEPS) == 1
