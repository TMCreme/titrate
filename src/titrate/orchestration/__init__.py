"""L5 orchestration: executor, scheduler, state builder, drafting, demo driver.

Nothing is re-exported here on purpose. ``state_builder`` and
``agent_run_repository`` both open a session's worth of machinery — SQLAlchemy,
``titrate.infra.db``, the ORM models — and a re-export would put all of it inside
the closure of anything that touches this package, including a module that only
wanted the drafting prompts. That is the trap ``decision/risk/__init__.py``
documents at the seam boundary, and it is cheaper to avoid than to diagnose.
Import the module you want by its full path.
"""
