from abc import ABC, abstractmethod
from typing import List, Tuple

class Decomposer(ABC):
    @abstractmethod
    def decompose(self, paragraph: str) -> Tuple[List[str], List[str]]:
        """Return (events, descriptives) from paragraph."""
        pass

class FactChecker(ABC):
    @abstractmethod
    def check(self, paragraph: str, fact: str) -> bool:
        """Return True if fact exists in paragraph."""
        pass

class Sorter(ABC):
    @abstractmethod
    def sort(self, paragraph: str, events: List[str]) -> List[str]:
        """Return sorted events."""
        pass