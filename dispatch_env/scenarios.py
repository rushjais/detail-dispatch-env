"""Example scenarios. Each is a function so callers always get a fresh object."""

from .models import Client, Detailer, Event, Job, Scenario


def new_booking() -> Scenario:
    """A contact form arrives; the agent should find an available detailer,
    confirm with them, assign, and text the client."""
    return Scenario(
        name="new_booking",
        detailers=[
            Detailer("d1", "Ana", "+15550001", {"sat-am", "sat-pm"}),
            Detailer("d2", "Ben", "+15550002", {"sun-am"}),
        ],
        events=[
            Event(
                "contact_form",
                sender="c1",
                form={"name": "Maria", "phone": "+15551001", "service": "interior detail", "slot": "sat-am"},
            )
        ],
        replies={
            "d1": [{"body": "Yep, I can take Saturday morning.", "consent": "yes"}],
            "c1": ["Perfect, thank you!"],
        },
    )


def detailer_cancels() -> Scenario:
    """An assigned detailer texts in sick; the agent should reassign and notify."""
    return Scenario(
        name="detailer_cancels",
        clients=[Client("c1", "Maria", "+15551001")],
        detailers=[
            Detailer("d1", "Ana", "+15550001", {"sat-pm"}),
            Detailer("d2", "Ben", "+15550002", {"sat-am", "sun-am"}),
        ],
        jobs=[Job("job-1", "c1", slot="sat-am", detailer_id="d1", status="assigned")],
        events=[Event("sms", sender="d1", body="Sorry, I'm sick and can't do Saturday morning.")],
        replies={"d2": [{"body": "Sure, I'll cover it.", "consent": "yes"}], "c1": ["Ok, thanks for letting me know."]},
    )


ALL = {s.__name__: s for s in (new_booking, detailer_cancels)}
