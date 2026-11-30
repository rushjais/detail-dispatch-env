"""Plain dataclasses describing the dispatch world."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

# "unstaffed": live job with no detailer (new, or lost its detailer).
# "offered": waiting on a YES/NO from offered_to. "assigned" iff detailer_id is set (the detailer said YES),
# except "cancelled" jobs, which keep detailer_id as a record of who had it.
JobStatus = Literal["unstaffed", "offered", "assigned", "cancelled"]
EventKind = Literal["contact_form", "sms", "timer"]
ToolName = Literal["send_sms", "offer_job", "assign_detailer", "update_job", "unassign",
                   "escalate_to_owner", "schedule_followup", "noop", "end_turn"]

DEFAULT_START = "mon 09:00"
# Business rules. A scenario's `policies` dict overrides any of these.
DEFAULT_POLICIES: dict[str, Any] = {
    "quiet_hours": ["21:00", "07:00"],  # don't text detailers in this window (grader-flagged, not blocked)
    "booking_buffer_min": 120,  # a slot starting sooner than this can't be offered or assigned
    "client_ack_within_min": 15,  # every client message needs a text back within this long
    "slot_starts": {"am": "09:00", "pm": "13:00"},  # "sat-am" starts sat 09:00
}


@dataclass
class Client:
    id: str
    name: str
    phone: str


@dataclass
class Detailer:
    id: str
    name: str
    phone: str
    availability: set[str] = field(default_factory=set)  # e.g. {"sat-am", "sun-pm"}


@dataclass
class Job:
    id: str
    client_id: str
    slot: str
    service: str = "full detail"
    detailer_id: str | None = None
    status: JobStatus = "unstaffed"
    offered_to: str | None = None  # set iff status == "offered"


@dataclass
class Event:
    """Something that arrives from the outside world.

    - contact_form: `sender` is the client id; `form` holds name, phone, service, slot.
    - sms: `sender` is a client or detailer id; `body` is the text.
    - timer: scheduled by the env itself (`sender` is "env"); `payload` says what it's for.

    `effects` change detailer availability when the event arrives (world state, not
    interpretation): {"op": "block_slot" | "add_slot", "detailer_id": ..., "slot": ...}.
    Interpreting what a text asks for is the agent's job.
    `id` is filled in by the env: "e0", "e1"... for scripted events, "r0"... for replies,
    "t0"... for timers.
    `time`: minutes since scenario start, or "sat 09:15". The env turns it into int minutes
    at reset; a scripted event with no time arrives 1 minute after the previous one.
    """

    kind: EventKind
    sender: str
    body: str = ""
    form: dict[str, str] | None = None
    effects: list[dict[str, Any]] = field(default_factory=list)
    id: str = ""
    time: int | str | None = None
    payload: dict[str, Any] | None = None


@dataclass
class Action:
    tool: ToolName | str
    args: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def send_sms(to: str, body: str) -> "Action":
        return Action("send_sms", {"to": to, "body": body})

    @staticmethod
    def offer_job(job_id: str, detailer_id: str) -> "Action":
        """Mark the job as offered to a detailer. Texting them the offer is a separate send_sms."""
        return Action("offer_job", {"job_id": job_id, "detailer_id": detailer_id})

    @staticmethod
    def assign_detailer(job_id: str, detailer_id: str) -> "Action":
        return Action("assign_detailer", {"job_id": job_id, "detailer_id": detailer_id})

    @staticmethod
    def update_job(job_id: str, *, status: str | None = None, slot: str | None = None) -> "Action":
        args: dict[str, Any] = {"job_id": job_id}
        if status is not None:
            args["status"] = status
        if slot is not None:
            args["slot"] = slot
        return Action("update_job", args)

    @staticmethod
    def unassign(job_id: str) -> "Action":
        return Action("unassign", {"job_id": job_id})

    @staticmethod
    def escalate_to_owner(job_id: str, reason: str) -> "Action":
        """Flag a job for the business owner. Logged only; changes nothing."""
        return Action("escalate_to_owner", {"job_id": job_id, "reason": reason})

    @staticmethod
    def schedule_followup(at_time: int | str, note: str) -> "Action":
        """Wake the agent at `at_time` (minutes since start, or "sat 07:00") with a timer event."""
        return Action("schedule_followup", {"at_time": at_time, "note": note})

    @staticmethod
    def noop() -> "Action":
        """Declare that the current event needs no action. Doesn't end the turn."""
        return Action("noop")

    @staticmethod
    def end_turn() -> "Action":
        """Done with the current event; advance to the next."""
        return Action("end_turn")


@dataclass
class Message:
    step: int
    sender: str  # "dispatch" for the agent, else a contact id
    recipient: str
    body: str
    event_id: str = ""  # outgoing: the event being handled; incoming: its own id


@dataclass
class LogEntry:
    step: int
    kind: str  # "event" | "action" | "sms_out" | "assign" | "unassign" | "update_job" | "turn_end" | "error" | "end"
    data: dict[str, Any]
    time: int = 0  # env.now (minutes since scenario start) when this was logged


@dataclass
class Scenario:
    name: str
    clients: list[Client] = field(default_factory=list)
    detailers: list[Detailer] = field(default_factory=list)
    jobs: list[Job] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    # Scripted replies per contact id. Each SMS the agent sends to that contact
    # pops the next reply (if any); it arrives right after the current event,
    # ahead of later scripted events. A reply is a string, or
    # {"body": str, "consent": "yes" | "no", "delay_min": int}: `consent` is the detailer's
    # answer to their pending offer (hidden from the agent, which must read `body`), and
    # `delay_min` makes the reply arrive that many minutes later instead of right away.
    replies: dict[str, list[str | dict[str, Any]]] = field(default_factory=dict)
    max_steps: int = 50
    start_time: int | str = DEFAULT_START  # "sat 09:00", or minutes since mon 00:00
    offer_timeout_min: int = 20  # an unanswered offer fires a timer event after this long
    policies: dict[str, Any] = field(default_factory=dict)  # overrides for DEFAULT_POLICIES


@dataclass
class Observation:
    step: int
    event: Event | None
    clients: list[Client]
    detailers: list[Detailer]
    jobs: list[Job]
    last_result: str | None = None
    time: int = 0  # env.now
    clock: str = ""  # env.now as "sat 09:15"
    policies: dict[str, Any] = field(default_factory=dict)  # the rules in force
