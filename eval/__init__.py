"""Measurement, kept outside the shipped package on purpose.

``eval/`` scores what ``src/titrate/`` produces. It is not importable from
``titrate`` and nothing in ``src/`` may import it: a metric that the system under
test can read is a metric the system under test can be tuned against by accident.
The dependency runs one way only — ``eval`` imports ``titrate``, never the
reverse.

Principle P5: a layer is not done until it is measured.
"""

from __future__ import annotations
