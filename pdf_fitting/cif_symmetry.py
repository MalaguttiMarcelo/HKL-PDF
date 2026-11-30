"""
Complete CIFs that name their space group but list no symmetry operators.

Many database exports (ICDD PDF cards, TOPAS, older programs) write only

    _symmetry_space_group_name_H-M p-3m1

and no ``_symmetry_equiv_pos_as_xyz`` loop. pymatgen does not recognise
symbols written in lower case or with unusual spacing, silently falls back
to P1 and keeps only the asymmetric-unit sites (Bi2Te, P-3m1: 5 sites instead
of 22). VESTA and TOPAS generate the operators from the symbol instead.

``install()`` patches pymatgen's ``CifFile.from_str`` once, so every CIF read
in the program (Structure.from_file, CifParser, the structure viewers and the
fitting models) gets the operators generated from the space-group symbol, or
from the International Tables number, when the file has none. CIFs that
already list operators are not changed.
"""

from __future__ import annotations

import re
from typing import List, Optional

_SYMOP_KEYS = (
    "_symmetry_equiv_pos_as_xyz",
    "_space_group_symop_operation_xyz",
    "_space_group_symop.operation_xyz",
)

_SYMBOL_KEYS = (
    "_symmetry_space_group_name_h-m",
    "_space_group_name_h-m_alt",
    "_space_group.name_h-m_alt",
    "_space_group_name_h-m",
)

_NUMBER_KEYS = (
    "_space_group_it_number",
    "_symmetry_int_tables_number",
    "_space_group.it_number",
)

_INSTALLED = False


def _tag_value(block: str, keys) -> Optional[str]:
    """Value of the first single-line tag in `keys` (case-insensitive)."""
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(None, 1)
        if parts[0].lower() in keys and len(parts) == 2:
            value = parts[1].strip()
            if value[:1] in ("'", '"') and value[-1:] == value[:1]:
                value = value[1:-1]
            value = value.strip()
            if value and value not in ("?", "."):
                return value
    return None


def _symbol_candidates(symbol: str) -> List[str]:
    text = symbol.strip()
    compact = re.sub(r"[\s_]+", "", text)
    out = []
    for candidate in (text, compact):
        if not candidate:
            continue
        for variant in (
            candidate,
            candidate[0].upper() + candidate[1:],
            candidate[0].upper() + candidate[1:].lower(),
        ):
            if variant not in out:
                out.append(variant)
    return out


def symmetry_operators(symbol: Optional[str], number: Optional[str] = None) -> Optional[List[str]]:
    """xyz operator strings for a space-group symbol or IT number, or None."""
    from pymatgen.symmetry.groups import SpaceGroup

    group = None

    for candidate in _symbol_candidates(symbol or ""):
        try:
            group = SpaceGroup(candidate)
            break
        except Exception:  # noqa: BLE001 - try the next spelling
            continue

    if group is None and number:
        try:
            group = SpaceGroup.from_int_number(int(float(number)))
        except Exception:  # noqa: BLE001
            group = None

    if group is None:
        return None

    return [operation.as_xyz_str() for operation in group.symmetry_ops]


def add_missing_symmetry_operators(text: str) -> str:
    """
    Return the CIF text with a symmetry-operator loop added to every data
    block that names a space group but lists no operators.
    """
    if not isinstance(text, str) or "data_" not in text.lower():
        return text

    # Split before every data_ header, keeping the headers.
    pieces = re.split(r"(?im)^(?=\s*data_)", text)
    changed = False
    output = []

    for block in pieces:
        lower = block.lower()

        if not block.strip() or any(key in lower for key in _SYMOP_KEYS):
            output.append(block)
            continue

        symbol = _tag_value(block, _SYMBOL_KEYS)
        number = _tag_value(block, _NUMBER_KEYS)

        if symbol is None and number is None:
            output.append(block)
            continue

        operators = symmetry_operators(symbol, number)

        if not operators:
            output.append(block)
            continue

        loop = "\nloop_\n_symmetry_equiv_pos_as_xyz\n" + "".join(
            f"  '{operator}'\n" for operator in operators
        )

        if not block.endswith("\n"):
            block += "\n"

        output.append(block + loop)
        changed = True

        print(
            "[CIF] No symmetry operators in the file: generated "
            f"{len(operators)} from space group "
            f"{symbol if symbol else '#' + str(number)}.",
            flush=True,
        )

    return "".join(output) if changed else text


def install() -> None:
    """Patch pymatgen's CIF reader once (idempotent)."""
    global _INSTALLED

    if _INSTALLED:
        return

    try:
        from pymatgen.io.cif import CifFile
    except Exception:  # noqa: BLE001 - pymatgen unavailable
        return

    original = CifFile.from_str.__func__

    def from_str(cls, string, *args, **kwargs):
        try:
            string = add_missing_symmetry_operators(string)
        except Exception as exc:  # noqa: BLE001 - never block reading
            print(f"[CIF] Could not complete symmetry operators: {exc}", flush=True)
        return original(cls, string, *args, **kwargs)

    CifFile.from_str = classmethod(from_str)
    _INSTALLED = True
