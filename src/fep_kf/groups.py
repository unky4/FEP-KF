"""Participant groups: fixed internal names, and the labels shown in figures, tables and logs.

The code refers to the two groups only by their internal names, ``controls`` and ``patients``,
which are also the values expected in the ``group`` column of the input data. Nothing depends on
the condition studied: to name it in the outputs (e.g. "Schizophrenia", "Depression"), change
:data:`GROUP_LABELS`.

Group differences in the model (``<parameter>_b_patients``) are patients minus controls.
"""

from __future__ import annotations

CONTROLS = "controls"
PATIENTS = "patients"

#: Internal group name -> code used in the model (the group term applies to code 1).
GROUPS: dict[str, int] = {CONTROLS: 0, PATIENTS: 1}

#: Labels shown in figures, tables and logs.
GROUP_LABELS: dict[str, str] = {CONTROLS: "Controls", PATIENTS: "Patients"}
