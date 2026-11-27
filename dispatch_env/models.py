"""Plain dataclasses describing the dispatch world."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

# "unstaffed": live job with no detailer (new, or lost its detailer). "assigned" iff detailer_id is set,
# except "cancelled" jobs, which keep detailer_id as a record of who had it.
JobStatus = Literal["unstaffed", "assigned", "cancelled"]
EventKind = Literal["contact_form", "sms"]
ToolName = Literal["send_sms", "assign_detailer", "update_job", "unassign", "noop", "end_turn"]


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


@dataclass
class Event:
    """Something that arrives from the outside world.

    - contact_form: `sender` is the client id; `form` holds name, phone, service, slot.
    - sms: `sender` is a client or detailer id; `body` is the text.

    `effects` change detailer availability when the event arrives (world state, not
    interpretation): {"op": "block_slot" | "add_slot", "detailer_id": ..., "slot": ...}.
    Interpreting what a text asks for is the agent's job.
    `id` is filled in by the env: "e0", "e1"... for scripted events, "r0"... for replies.
    """

    kind: EventKind
    sender: str
    body: str = ""
    form: dict[str, str] | None = None
    effects: list[dict[str, Any]] = field(default_factory=list)
    id: str = ""


@dataclass
class Action:
    tool: ToolName | str
    args: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def send_sms(to: str, body: str) -> "Action":
        return Action("send_sms", {"to": to, "body": body})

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


@dataclass
class Scenario:
    name: str
    clients: list[Client] = field(default_factory=list)
    detailers: list[Detailer] = field(default_factory=list)
    jobs: list[Job] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    # Scripted replies per contact id. Each SMS the agent sends to that contact
    # pops the next reply (if any); it arrives right after the current event,
    # ahead of later scripted events.
    replies: dict[str, list[str]] = field(default_factory=dict)
    max_steps: int = 50


@dataclass
class Observation:
    step: int
    event: Event | None
    clients: list[Client]
    detailers: list[Detailer]
    jobs: list[Job]
    last_result: str | None = None
