"""Architecture Layer Validation & Dependency Rules Allowlist."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ArchitectureAllowlistEntry:
    source_file: str
    imported_module: str
    violation_type: str
    owner: str
    reason: str
    removal_phase: str
    removal_condition: str


# Zero active technical-debt exemptions!
# Every entry added here must be bounded, owned, and verified live
# by test_allowlist_entries_are_valid() in tests/architecture/test_dependency_rules.py.
ARCHITECTURE_ALLOWLIST: list[ArchitectureAllowlistEntry] = []


def is_allowed(source_file: str, imported_module: str, violation_type: str) -> bool:
    source_norm = source_file.replace("\\", "/").strip("/")
    for entry in ARCHITECTURE_ALLOWLIST:
        entry_source = entry.source_file.replace("\\", "/").strip("/")
        if source_norm == entry_source and entry.violation_type == violation_type:
            if (
                imported_module == entry.imported_module
                or imported_module.startswith(entry.imported_module + ".")
            ):
                return True
    return False
