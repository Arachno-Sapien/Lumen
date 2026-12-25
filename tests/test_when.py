from datetime import datetime, timedelta

import pytest

from lumen.when import parse_length, parse_when, say_length, say_when

NOW = datetime(2026, 12, 24, 15, 0)  # a Thursday, 3 PM


@pytest.mark.parametrize(
    "said,due,task",
    [
        ("remind me to call Ali at 5 pm", (24, 17, 0), "call Ali"),
        ("Remind me at 5:30 p.m. to take my tablets.", (24, 17, 30), "take my tablets"),
        ("Remind me to check the oven in ten minutes.", (24, 15, 10), "check the oven"),
        ("Remind me in half an hour to stretch.", (24, 15, 30), "stretch"),
        ("Remind me in an hour and a half to stretch.", (24, 16, 30), "stretch"),
        ("Please remind me tomorrow at nine to pay the bill.", (25, 9, 0), "pay the bill"),
        ("Remind me to lock the door tonight.", (24, 20, 0), "lock the door"),
        ("Set a reminder for Friday at noon to buy two apples.", (25, 12, 0), "buy two apples"),
        ("Remind me at 5 to feed the cat.", (24, 17, 0), "feed the cat"),
        ("Remind me at 2 to feed the cat.", (25, 2, 0), "feed the cat"),
        ("Remind me at half past six to eat.", (24, 18, 30), "eat"),
        ("Remind me tomorrow to water the plants.", (25, 9, 0), "water the plants"),
        ("Remind me on Monday evening at 7 to call home.", (28, 19, 0), "call home"),
        ("Set a reminder for two minutes to check the rice.", (24, 15, 2), "check the rice"),
        ("Be a reminder for two minutes.", (24, 15, 2), ""),
        ("Remind me to rest for two minutes at 5.", (24, 17, 0), "rest for two minutes"),
    ],
)
def test_parse_when(said, due, task):
    when, what = parse_when(said, NOW)
    assert (when.day, when.hour, when.minute) == due and what == task


def test_no_time_given():
    assert parse_when("Remind me to call Ali.", NOW) == (None, "call Ali")


def test_say_when():
    assert say_when(datetime(2026, 12, 24, 17, 0), NOW) == "today at 5 PM"
    assert say_when(datetime(2026, 12, 25, 9, 5), NOW) == "tomorrow at 9:05 AM"
    assert say_when(datetime(2026, 12, 28, 19, 0), NOW) == "on Monday at 7 PM"


@pytest.mark.parametrize("said,seconds,back", [
    ("Keep a timer of 60 seconds.", 60, "1 minute"), ("a ten-minute timer", 600, "10 minutes"), ("half an hour", 1800, "30 minutes"),
    ("an hour and ten minutes", 4200, "1 hour 10 minutes"), ("a minute and a half", 90, "1 minute 30 seconds"), ("2 hours and a half", 9000, "2 hours 30 minutes"),
])
def test_lengths_of_time(said, seconds, back):
    assert parse_length(said) == timedelta(seconds=seconds) and say_length(parse_length(said)) == back


def test_no_length_is_not_zero():
    assert parse_length("Set a timer.") is None
