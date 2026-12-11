import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from utils.registry import Pluggable, Registry


class CSMS(Pluggable):
    """Base class for real-time charging power disposition strategies. Subclasses must implement
    allocate. Selected with the config key cpo_energy_management: a subclass with a `name` in a
    file of this folder is selectable under that name (see utils/registry.py)."""
    registry = Registry('cpo_energy_management', 'agents/cpo_agent/csms')

    def __init__(self, agent):
        self.agent = agent
        self.model = agent.model

    def allocate(self) -> None:
        """Distribute available site power across active charger types and update each charge point."""
        raise NotImplementedError(f"{type(self).__name__} must implement allocate")
