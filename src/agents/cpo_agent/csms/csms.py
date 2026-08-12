import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))


class CSMS:
    """Base class for real-time charging power disposition strategies. Subclasses must implement allocate."""
    def __init__(self, agent):
        self.agent = agent
        self.model = agent.model

    def allocate(self) -> None:
        """Distribute available site power across active charger types and update each charge point."""
        raise NotImplementedError(f"{type(self).__name__} must implement allocate")
