"""Registries of the pluggable modules (planners, battery models, reservation controllers, ...).

Every kind of pluggable module has a base class that carries one `Registry` and a folder. A module
is a subclass of that base class with a `name`; the name is what the run configuration selects it
with. Nothing else has to be edited to add one:

    # src/agents/bet_agent/planning_model/planning_strategies/my_planner.py
    class MyPlanner(BETPlanningBase):
        name = 'my_planner'
        ...

    # config/model_parameters.yaml
    bet_planning_logic: 'my_planner'

The registry imports every Python file of its folder the first time a module is asked for, and
`Pluggable.__init_subclass__` enters each named subclass as its file is imported. Files whose name
starts with an underscore are skipped, so unfinished work can stay in the folder.
"""
import importlib
import os
import pkgutil

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Registry:
    """Name -> class of one kind of pluggable module.

    config_key: the configuration key that selects the module (used in error messages).
    folder:     folder below src/ whose files define the modules, e.g. 'models/battery'.
    """

    def __init__(self, config_key: str, folder: str):
        self.config_key = config_key
        self.folder = folder
        self._items = {}
        self._scanned = False

    def add(self, name: str, cls) -> None:
        registered = self._items.get(name)
        if registered is not None and registered is not cls:
            raise ValueError(
                f"{self.config_key} {name!r} is defined twice: by {registered.__module__}.{registered.__name__} "
                f"and by {cls.__module__}.{cls.__name__}.")
        self._items[name] = cls

    def _scan(self) -> None:
        """Import every module file of the folder, which registers the classes they define."""
        self._scanned = True
        package = self.folder.replace('/', '.')
        for info in pkgutil.iter_modules([os.path.join(SRC_DIR, self.folder)]):
            if info.name.startswith('_'):
                continue
            try:
                importlib.import_module(f"{package}.{info.name}")
            except Exception as error:
                self._scanned = False
                raise ImportError(
                    f"Could not import src/{self.folder}/{info.name}.py while collecting the "
                    f"{self.config_key} modules: {type(error).__name__}: {error}") from error

    def get(self, name: str):
        """The class registered under `name`, or an error naming the registered ones."""
        if not self._scanned:
            self._scan()
        if name not in self._items:
            raise NotImplementedError(
                f"No {self.config_key} {name!r} found in src/{self.folder}. Available: {self.names()}")
        return self._items[name]

    def names(self) -> list:
        if not self._scanned:
            self._scan()
        return sorted(self._items)


class Pluggable:
    """Mixin for the base class of one kind of pluggable module.

    The base class sets `registry`; a subclass that sets its own `name` is entered in it. A
    subclass without a `name` of its own (an intermediate class, or a variant that is only used
    as a parent) is not selectable.
    """
    name = None
    registry = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        name = cls.__dict__.get('name')
        if name is not None:
            if cls.registry is None:
                raise TypeError(f"{cls.__name__} sets name {name!r} but its base class has no registry.")
            cls.registry.add(name, cls)
