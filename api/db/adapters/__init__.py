"""SQLite driven adapters for application repository ports.

The adapters deliberately support two lifecycles:

* standalone calls (the historical API) open and commit their own connection;
* a connection-bound instance is created by :class:`DbUnitOfWork` and never
  commits or rolls back, so several repositories can participate in one
  transaction.

Raw SQL remains in ``api.db.repositories``.  This package is the outbound
adapter boundary and contains only connection/row mapping concerns: one module
per subject, and everybody else imports from the package itself.
"""
from api.db.adapters.advice import (
    SqliteAdvisorSessionRepositoryAdapter,
    SqliteEnteredFigureRepositoryAdapter,
    SqlitePMReviewSignoffRepositoryAdapter,
    SqliteThesisExceptionRepositoryAdapter,
)
from api.db.adapters.arena import SqliteArenaStoreAdapter
from api.db.adapters.earnings_call import SqliteEarningsCallWorkflowAdapter
from api.db.adapters.equity import (
    SqliteAnalystCacheAdapter,
    SqliteInsiderLedgerAdapter,
    SqliteInsiderSyncAdapter,
    SqliteValuationLedgerAdapter,
)
from api.db.adapters.health import SqliteAiBudgetAdapter, SqliteDataHealthAdapter, SqliteDatabaseHealthAdapter
from api.db.adapters.institutional import SqliteInstitutionalLedgerRepositoryAdapter
from api.db.adapters.jobs import SqliteJobRepositoryAdapter, SqliteNotificationOutboxAdapter
from api.db.adapters.kanban import SqliteKanbanRepositoryAdapter, SqliteNewsFunnelCardAdapter
from api.db.adapters.net_worth import SqliteNetWorthItemsAdapter
from api.db.adapters.notebooklm import (
    SqliteEquityExportRepositoryAdapter,
    SqliteMacroExportRepositoryAdapter,
    SqliteNotebookLMCardRepositoryAdapter,
    SqliteNotebookLMJobRepositoryAdapter,
    SqliteNotebookLMWorkerStateAdapter,
)
from api.db.adapters.roundtable import SqliteRoundtableRepositoryAdapter

__all__ = [
    "SqliteAdvisorSessionRepositoryAdapter",
    "SqliteAiBudgetAdapter",
    "SqliteAnalystCacheAdapter",
    "SqliteArenaStoreAdapter",
    "SqliteDataHealthAdapter",
    "SqliteDatabaseHealthAdapter",
    "SqliteEarningsCallWorkflowAdapter",
    "SqliteEnteredFigureRepositoryAdapter",
    "SqliteEquityExportRepositoryAdapter",
    "SqliteInsiderLedgerAdapter",
    "SqliteInsiderSyncAdapter",
    "SqliteInstitutionalLedgerRepositoryAdapter",
    "SqliteJobRepositoryAdapter",
    "SqliteKanbanRepositoryAdapter",
    "SqliteMacroExportRepositoryAdapter",
    "SqliteNetWorthItemsAdapter",
    "SqliteNewsFunnelCardAdapter",
    "SqliteNotebookLMCardRepositoryAdapter",
    "SqliteNotebookLMJobRepositoryAdapter",
    "SqliteNotebookLMWorkerStateAdapter",
    "SqliteNotificationOutboxAdapter",
    "SqlitePMReviewSignoffRepositoryAdapter",
    "SqliteRoundtableRepositoryAdapter",
    "SqliteThesisExceptionRepositoryAdapter",
    "SqliteValuationLedgerAdapter",
]
