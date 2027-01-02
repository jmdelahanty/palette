"""The intake class: which route admitted a recording into Palette.

One label, written once into the recording manifest and the analysis Zarr root
under the same names, and never changed afterwards
(docs/design/2026-12-24-external-orange-intake, section 7). Today only the
external import writes it (``external_unsealed_v1``). The lab's sealed route
writes no label, so a recording that carries none was admitted by the sealed
route or before the label existed; nothing relabels it, and nothing writes
``sealed_transfer_v2`` yet. The registry compares a store's root with its
``recordings`` row: a sealed store whose root states any class is refused
there. If the sealed importer ever writes the label, its registration must
write the row's class in the same change.

A reader that must treat the two routes differently (a frame-clock loader, a
set builder) reads ``intake_class`` and, for an external recording,
``producer_profile_id``: the profile the person who started the import chose.
"""

from __future__ import annotations

INTAKE_CLASS_ATTR = "intake_class"
PRODUCER_PROFILE_ID_ATTR = "producer_profile_id"

INTAKE_CLASS_SEALED = "sealed_transfer_v2"
INTAKE_CLASS_EXTERNAL = "external_unsealed_v1"
INTAKE_CLASSES = (INTAKE_CLASS_SEALED, INTAKE_CLASS_EXTERNAL)

__all__ = [
    "INTAKE_CLASSES",
    "INTAKE_CLASS_ATTR",
    "INTAKE_CLASS_EXTERNAL",
    "INTAKE_CLASS_SEALED",
    "PRODUCER_PROFILE_ID_ATTR",
]
