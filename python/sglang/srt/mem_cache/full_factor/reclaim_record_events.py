"""Opt-in write witnesses, independent of reclaim policy and scope lifetime.

Install Record hooks once at process level. Scopes only select a ContextVar
frame exposing disabled, store, disable(reason), and the two note_* methods.
Static values must already be canonical (tuple tokens, range slots, frozen
binding). Explicit object/base-method calls and __dict__ edits bypass hooks;
these hooks do not certify such writes or mutable field contents as supported.
"""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from inspect import getattr_static
import sys
from threading import Lock


STATIC_FIELDS = frozenset({
    "group", "tokens", "slots", "generation", "valid", "tree", "binding",
    "_extra_key", "node", "node_id", "span_start", "span_stop", "ref",
    "_tree_prefix_tokens", "_tree_edge_key", "_tree_boundary_ref",
    "__dict__", "__class__",
})
active_frame = ContextVar("record_write_observation", default=None)
_record_type = None
_install_lock = Lock()


def _record_setattr(record, name, value):
    frame = active_frame.get()
    if frame is not None and not frame.disabled and name in STATIC_FIELDS:
        frame.note_record_write(record, name)
    object.__setattr__(record, name, value)


def _record_delattr(record, name):
    frame = active_frame.get()
    if frame is not None and not frame.disabled and name in STATIC_FIELDS:
        frame.note_record_write(record, name)
    object.__delattr__(record, name)


def install_record_tracking() -> bool:
    """Install only on the original Record implementation; never wrap strangers."""
    global _record_type
    with _install_lock:
        module = sys.modules.get("sglang.srt.mem_cache.full_factor.full_factor_cache")
        if module is None:
            try:
                module = import_module("sglang.srt.mem_cache.full_factor.full_factor_cache")
            except ImportError:
                return False
        record = vars(module).get("Record")
        if type(record) is not type:
            return False
        if _record_type is not None and record is not _record_type:
            return False
        if _record_type is record and tracking_supported():
            return True
        setter = getattr_static(record, "__setattr__")
        deleter = getattr_static(record, "__delattr__")
        if ((setter is not object.__setattr__ and setter is not _record_setattr)
                or (deleter is not object.__delattr__ and deleter is not _record_delattr)):
            return False
        if setter is object.__setattr__:
            record.__setattr__ = _record_setattr
        if deleter is object.__delattr__:
            record.__delattr__ = _record_delattr
        _record_type = record
        return True


def tracking_supported() -> bool:
    """Check the current external class and exact installed method identities."""
    module = sys.modules.get("sglang.srt.mem_cache.full_factor.full_factor_cache")
    return (_record_type is not None and module is not None
            and vars(module).get("Record") is _record_type
            and vars(_record_type).get("__setattr__") is _record_setattr
            and vars(_record_type).get("__delattr__") is _record_delattr)


@contextmanager
def observation_scope(frame):
    """Observe one frame, revoking both frames on any nested observation."""
    previous = active_frame.get()
    if previous is not None:
        previous.disable("nested_observation")
        frame.disable("nested_observation")
    token = active_frame.set(frame)
    try:
        yield frame
    finally:
        active_frame.reset(token)


class _DirectoryWrites:
    def _notify(self, operation, key):
        frame = active_frame.get()
        if frame is not None and not frame.disabled and frame.store is self.owner:
            frame.note_directory_write(self, operation, key)

    def __setitem__(self, key, value):
        self._notify("set", key)
        return super().__setitem__(key, value)

    def __delitem__(self, key):
        if super().__contains__(key):
            self._notify("delete", key)
        return super().__delitem__(key)

    def pop(self, key, /, *default):
        if len(default) > 1:
            return super().pop(key, *default)
        if super().__contains__(key):
            self._notify("delete", key)
        return super().pop(key, *default)

    def clear(self):
        if super().__len__():
            self._notify("clear", None)
        return super().clear()

    def update(self, /, *args, **kwargs):
        # A generator may write before failing. Revoke before consuming it,
        # without enumerating keys just to discover the affected directory.
        if args or kwargs:
            self._notify("update", None)
        return super().update(*args, **kwargs)

    def setdefault(self, key, default=None, /):
        if not super().__contains__(key):
            self._notify("setdefault", key)
        return super().setdefault(key, default)

    def __ior__(self, other):
        self._notify("ior", None)
        return super().__ior__(other)


class TrackedRecords(_DirectoryWrites, OrderedDict):
    """Ordered record directory. Constructor: TrackedRecords(owner, items=())."""

    kind = "records"

    def __init__(self, owner, items=()):
        if "owner" in vars(self):
            self._notify("reinitialize", None)
            OrderedDict.__init__(self, items)
        else:
            OrderedDict.__init__(self)
            for key, value in OrderedDict(items).items():
                OrderedDict.__setitem__(self, key, value)
        self.owner = owner

    def copy(self):
        """Return an ordinary shallow snapshot, with no owner or write hooks."""
        return OrderedDict(self)

    __copy__ = copy

    def popitem(self, last=True):
        last = bool(last)
        if OrderedDict.__len__(self):
            iterator = (OrderedDict.__reversed__(self) if last else
                        OrderedDict.__iter__(self))
            self._notify("delete", next(iterator))
        return OrderedDict.popitem(self, last=last)

    def move_to_end(self, key, last=True):
        if OrderedDict.__contains__(self, key):
            self._notify("move_to_end", key)
        return OrderedDict.move_to_end(self, key, last=last)


class TrackedOwners(_DirectoryWrites, dict):
    """Node-owner directory. Constructor: TrackedOwners(owner, items=())."""

    kind = "owners"
    __copy__ = dict.copy

    def __init__(self, owner, items=()):
        if "owner" in vars(self):
            self._notify("reinitialize", None)
        dict.__init__(self, items)
        self.owner = owner

    def popitem(self):
        if dict.__len__(self):
            self._notify("delete", next(dict.__reversed__(self)))
        return dict.popitem(self)


_MUTATORS = (
    "__setitem__", "__delitem__", "pop", "popitem", "clear", "update",
    "setdefault", "__ior__", "__init__",
)
_DIRECTORY_METHODS = {
    cls: {name: getattr_static(cls, name) for name in names}
    for cls, names in (
        (TrackedRecords, _MUTATORS + ("move_to_end", "_notify")),
        (TrackedOwners, _MUTATORS + ("_notify",)),
    )
}


def _directory_class_supported(cls):
    own, inherited = vars(cls), vars(_DirectoryWrites)
    return all(own.get(name, inherited.get(name)) is method
               for name, method in _DIRECTORY_METHODS[cls].items())


def _tracked_supported(directory, cls, owner, kind):
    if type(directory) is not cls:
        return False
    attributes, class_attributes = vars(directory), vars(cls)
    actual_kind = attributes.get("kind", class_attributes.get("kind"))
    return (attributes.get("owner") is owner
            and "owner" not in class_attributes
            and type(actual_kind) is str and actual_kind == kind
            and _directory_class_supported(cls)
            and not any(name in attributes for name in _DIRECTORY_METHODS[cls]))


def directories_supported(store) -> bool:
    """Accept exact original directories or an exact, pinned tracked pair."""
    records, owners = store.records, store._node_records
    return ((type(records) is OrderedDict and type(owners) is dict)
            or (_tracked_supported(records, TrackedRecords, store, "records")
                and _tracked_supported(owners, TrackedOwners, store, "owners")))


def ensure_record_directories(store) -> bool:
    """Opt-in conversion; return False without changing unsupported directories."""
    records, owners = store.records, store._node_records
    if type(records) is OrderedDict and type(owners) is dict:
        if not all(_directory_class_supported(cls)
                   for cls in (TrackedRecords, TrackedOwners)):
            return False
        tracked_records = TrackedRecords(store, records)
        tracked_owners = TrackedOwners(store, owners)
        store.records, store._node_records = tracked_records, tracked_owners
        return True
    return (_tracked_supported(records, TrackedRecords, store, "records")
            and _tracked_supported(owners, TrackedOwners, store, "owners"))
