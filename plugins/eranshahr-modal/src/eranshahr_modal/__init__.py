"""Optional Modal (modal.com) execution backend for eranshahr (``docs/p7-modal.md``).

The entry point ``modal`` in group ``eranshahr.executors`` resolves to
:class:`ModalExecutor`. The Modal SDK is imported only when a job is run (install it with
``uv sync --group modal``); planning jobs and uploads needs only eranshahr.
"""

from eranshahr_modal.backend import ModalExecutor

__all__ = ["ModalExecutor"]
