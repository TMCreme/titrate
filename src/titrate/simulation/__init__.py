"""L5 simulation: supplier personas, simulator, corpus generator, recording.

The seam surface is re-exported here so a caller writes
``from titrate.simulation import SupplierSimulator, PERSONAS`` rather than
reaching three modules deep for seam I7. That is safe for **this** package and
for one specific reason worth writing down: nothing in ``decision/`` imports
``simulation/``, so the closure of these imports — pydantic (via
``domain.schemas``), ``infra.clock``, ``infra.config`` — never reaches seam I5's
isolation test. The same re-export in a ``decision/`` package root breaks it, as
``decision/risk/__init__.py`` records at length. Do not copy the pattern
upward.

``generator`` is deliberately **not** re-exported. It is the corpus builder, it
carries the whole 120-quote rendering apparatus and its own ``__main__``, and
nothing that wants to simulate a supplier reply wants any of it. Import
``titrate.simulation.generator`` by path.
"""

from titrate.simulation.messages import (
    Message,
    MessageRole,
    ReplyOutcome,
    Silence,
    SuppliedField,
    SupplierReply,
    outcome_from_dict,
    thread_supplied,
)
from titrate.simulation.personas import PERSONAS, Persona, PersonaName, persona_for
from titrate.simulation.recording import (
    Conversation,
    ConversationDivergence,
    ConversationNotRecordedError,
    ConversationRecorder,
    ConversationReplayer,
    ConversationSource,
    ConversationTurn,
    build_conversation_source,
    conversation_path,
    conversations_dir,
    run_scripted_conversation,
    scripted_quote,
    without_model_call,
)
from titrate.simulation.simulator import SupplierSimulator, parse_request, states_every_value

__all__ = [
    "PERSONAS",
    "Conversation",
    "ConversationDivergence",
    "ConversationNotRecordedError",
    "ConversationRecorder",
    "ConversationReplayer",
    "ConversationSource",
    "ConversationTurn",
    "Message",
    "MessageRole",
    "Persona",
    "PersonaName",
    "ReplyOutcome",
    "Silence",
    "SuppliedField",
    "SupplierReply",
    "SupplierSimulator",
    "build_conversation_source",
    "conversation_path",
    "conversations_dir",
    "outcome_from_dict",
    "parse_request",
    "persona_for",
    "run_scripted_conversation",
    "scripted_quote",
    "states_every_value",
    "thread_supplied",
    "without_model_call",
]
