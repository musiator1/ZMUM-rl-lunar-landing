from abc import ABC, abstractmethod


class Agent(ABC):
    """Bazowa klasa agenta. Dziedzicz po niej jak implementujesz własnego
    """

    @abstractmethod
    def act(self, state, deterministic=False):
        """Zwraca akcję (int 0-3). Przy deterministic=True (walidacja) ma być bez eksploracji"""

    @abstractmethod
    def save(self, path):
        """Zapisz agenta do katalogu path (katalog istnieje w momencie uzycia, nie trzeba tworzyc)."""

    @abstractmethod
    def load(self, path):
        """Wczytaj agenta z katalogu path."""