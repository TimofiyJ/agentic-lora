"""Controlled vocabularies (spec §6.4) and the bundled SPDX license table.

``other`` covers non-SPDX licenses such as the Llama community licenses (spec Q15).
"""

from typing import NamedTuple

TASKS: tuple[str, ...] = (
    "text-to-sql",
    "code-generation",
    "summarization",
    "classification",
    "extraction",
    "question-answering",
    "translation",
    "rewriting",
    "reasoning",
    "math",
    "chat",
    "tool-use",
    "other",
)

DOMAINS: tuple[str, ...] = (
    "general",
    "medical",
    "legal",
    "finance",
    "science",
    "chemistry",
    "biology",
    "cybersecurity",
    "code",
    "education",
    "customer-support",
    "other",
)


class LicenseTerms(NamedTuple):
    """Derived license flags stored on adapters."""

    commercial: bool
    derivatives: bool
    attribution: bool


SPDX_LICENSES: dict[str, LicenseTerms] = {
    "MIT": LicenseTerms(True, True, True),
    "Apache-2.0": LicenseTerms(True, True, True),
    "BSD-2-Clause": LicenseTerms(True, True, True),
    "BSD-3-Clause": LicenseTerms(True, True, True),
    "ISC": LicenseTerms(True, True, True),
    "MPL-2.0": LicenseTerms(True, True, True),
    "LGPL-3.0-only": LicenseTerms(True, True, True),
    "GPL-3.0-only": LicenseTerms(True, True, True),
    "AGPL-3.0-only": LicenseTerms(True, True, True),
    "CC0-1.0": LicenseTerms(True, True, False),
    "CC-BY-4.0": LicenseTerms(True, True, True),
    "CC-BY-SA-4.0": LicenseTerms(True, True, True),
    "CC-BY-NC-4.0": LicenseTerms(False, True, True),
    "CC-BY-NC-SA-4.0": LicenseTerms(False, True, True),
    "CC-BY-ND-4.0": LicenseTerms(True, False, True),
    "OpenRAIL": LicenseTerms(True, True, True),
    "Unlicense": LicenseTerms(True, True, False),
    "0BSD": LicenseTerms(True, True, False),
    "AFL-3.0": LicenseTerms(True, True, True),
    "AGPL-3.0-or-later": LicenseTerms(True, True, True),
    "Apache-1.1": LicenseTerms(True, True, True),
    "Artistic-2.0": LicenseTerms(True, True, True),
    "BSD-1-Clause": LicenseTerms(True, True, True),
    "BSD-3-Clause-Clear": LicenseTerms(True, True, True),
    "BSD-4-Clause": LicenseTerms(True, True, True),
    "BSL-1.0": LicenseTerms(True, True, True),
    "BigScience-BLOOM-RAIL-1.0": LicenseTerms(True, True, True),
    "BigScience-OpenRAIL-M": LicenseTerms(True, True, True),
    "CC-BY-1.0": LicenseTerms(True, True, True),
    "CC-BY-2.0": LicenseTerms(True, True, True),
    "CC-BY-2.5": LicenseTerms(True, True, True),
    "CC-BY-3.0": LicenseTerms(True, True, True),
    "CC-BY-NC-1.0": LicenseTerms(False, True, True),
    "CC-BY-NC-2.0": LicenseTerms(False, True, True),
    "CC-BY-NC-2.5": LicenseTerms(False, True, True),
    "CC-BY-NC-3.0": LicenseTerms(False, True, True),
    "CC-BY-NC-ND-3.0": LicenseTerms(False, False, True),
    "CC-BY-NC-ND-4.0": LicenseTerms(False, False, True),
    "CC-BY-NC-SA-2.0": LicenseTerms(False, True, True),
    "CC-BY-NC-SA-3.0": LicenseTerms(False, True, True),
    "CC-BY-ND-3.0": LicenseTerms(True, False, True),
    "CC-BY-SA-3.0": LicenseTerms(True, True, True),
    "CDLA-Permissive-1.0": LicenseTerms(True, True, True),
    "CDLA-Permissive-2.0": LicenseTerms(True, True, True),
    "CDLA-Sharing-1.0": LicenseTerms(True, True, True),
    "CreativeML-OpenRAIL-M": LicenseTerms(True, True, True),
    "ECL-2.0": LicenseTerms(True, True, True),
    "EPL-1.0": LicenseTerms(True, True, True),
    "EPL-2.0": LicenseTerms(True, True, True),
    "EUPL-1.1": LicenseTerms(True, True, True),
    "EUPL-1.2": LicenseTerms(True, True, True),
    "GFDL-1.3-only": LicenseTerms(True, True, True),
    "GPL-2.0-only": LicenseTerms(True, True, True),
    "GPL-2.0-or-later": LicenseTerms(True, True, True),
    "GPL-3.0-or-later": LicenseTerms(True, True, True),
    "LGPL-2.1-only": LicenseTerms(True, True, True),
    "LGPL-2.1-or-later": LicenseTerms(True, True, True),
    "LGPL-3.0-or-later": LicenseTerms(True, True, True),
    "LPPL-1.3c": LicenseTerms(True, True, True),
    "MIT-0": LicenseTerms(True, True, False),
    "MPL-1.1": LicenseTerms(True, True, True),
    "MS-PL": LicenseTerms(True, True, True),
    "NCSA": LicenseTerms(True, True, True),
    "ODC-By-1.0": LicenseTerms(True, True, True),
    "ODbL-1.0": LicenseTerms(True, True, True),
    "OFL-1.1": LicenseTerms(True, True, True),
    "OSL-3.0": LicenseTerms(True, True, True),
    "PDDL-1.0": LicenseTerms(True, True, False),
    "PostgreSQL": LicenseTerms(True, True, True),
    "Python-2.0": LicenseTerms(True, True, True),
    "WTFPL": LicenseTerms(True, True, False),
    "Zlib": LicenseTerms(True, True, True),
    "other": LicenseTerms(False, False, True),
}

_SPDX_BY_LOWER: dict[str, str] = {lic.lower(): lic for lic in SPDX_LICENSES}


def canonical_license(value: str | None) -> str | None:
    """Return the canonical SPDX id for a case-insensitive match, else None.

    HF cards use lowercase ids (``apache-2.0``); custom HF ids such as
    ``llama3.1`` map to ``other``.

    Args:
        value: License id as typed or read from an HF card.

    Returns:
        The canonical id, ``other`` for HF custom ids, or None if unknown.
    """
    if not value:
        return None
    key = value.strip().lower()
    if key in _SPDX_BY_LOWER:
        return _SPDX_BY_LOWER[key]
    if key in HF_CUSTOM_LICENSES:
        return "other"
    return None


HF_CUSTOM_LICENSES: frozenset[str] = frozenset(
    {"llama2", "llama3", "llama3.1", "llama3.2", "llama3.3", "llama4", "gemma", "deepseek", "qwen", "apple-ascl"}
)
