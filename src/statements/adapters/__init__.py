"""Registry of bank adapters. Add a bank by writing one module and listing it here."""

from statements.adapters.base import BankAdapter
from statements.adapters.maybank import MaybankAdapter

ADAPTERS: dict[str, BankAdapter] = {a.name: a for a in (MaybankAdapter(),)}
