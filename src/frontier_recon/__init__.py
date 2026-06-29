"""frontier-recon — grounded research reconnaissance.

Public API:
    from frontier_recon import recon
    brief = recon("efficient long-context attention", depth="standard")

Every non-trivial claim in the returned brief resolves to a source that was actually
fetched in the run and stored in the evidence store. The citation guard (see
``frontier_recon.guard``) enforces this and is exercised in CI.
"""

from .config import Settings, ProviderKeys, __version__
from .recon import recon
from .schema import Brief, Knobs, brief_json_schema
from .guard import check_brief, enforce, GuardReport
from .evidence import EvidenceStore

__all__ = [
    "recon",
    "Brief",
    "Knobs",
    "Settings",
    "ProviderKeys",
    "EvidenceStore",
    "check_brief",
    "enforce",
    "GuardReport",
    "brief_json_schema",
    "__version__",
]
