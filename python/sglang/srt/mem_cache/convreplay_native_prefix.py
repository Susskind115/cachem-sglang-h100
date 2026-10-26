"""Borrowed native token ranges, not content digests or a second prefix tree.

Producers must keep existing elements stable while a range is retained. Appending
outside the range or rebinding the producer's field is allowed. Planner families
replace their prefix lists; request input arrays follow the same content-stable
contract. Foreign mutable buffers require an explicit producer-side snapshot.
"""

from array import array
from dataclasses import dataclass, field
from typing import ClassVar

from sglang.srt.mem_cache.radix_cache import RadixKey


@dataclass(frozen=True, eq=False)
class NativePrefix:
    _tokens: object = field(repr=False)
    _start: int
    _stop: int
    namespace: str | None = None
    _key_cache: object = field(default=None, init=False, repr=False)
    _array_cache: object = field(default=None, init=False, repr=False)
    _root: object = field(default=None, init=False, repr=False)
    prefix_hash: ClassVar[None] = None
    __hash__ = None

    def __post_init__(self):
        if (type(self._start) is not int or type(self._stop) is not int
                or not 0 <= self._start <= self._stop <= len(self._tokens)):
            raise ValueError("Native prefix range is outside its input")
        if self.namespace is not None and type(self.namespace) is not str:
            raise ValueError("Native prefix namespace must be a string or None")

    @classmethod
    def from_tokens(cls, tokens, stop=None, namespace=None):
        if isinstance(tokens, cls):
            if namespace is not None and namespace != tokens.namespace:
                raise ValueError("Native prefix namespace cannot be relabeled")
            return tokens if stop is None else tokens.prefix(stop)
        if isinstance(tokens, RadixKey):
            result = cls.from_key(tokens)
            if namespace is not None and namespace != result.namespace:
                raise ValueError("Native key namespace cannot be relabeled")
            return result if stop is None else result.prefix(stop)
        return cls(tokens, 0, len(tokens) if stop is None else stop, namespace)

    @classmethod
    def from_key(cls, key):
        if not isinstance(key, RadixKey) or key.is_bigram:
            raise ValueError("Native prefix requires a regular RadixKey")
        return cls(key.token_ids, 0, len(key), key.extra_key)

    @property
    def source(self):
        return self._tokens

    @property
    def token_length(self):
        return len(self)

    @property
    def key(self):
        cached = self._key_cache
        if cached is None:
            # Whole-prefix views use RadixKey's existing limit without a copy.
            raw = (self._tokens if self._start == 0
                   else self._tokens[self._start:self._stop])
            cached = RadixKey(raw, self.namespace, limit=len(self))
            object.__setattr__(self, "_key_cache", cached)
        return cached

    def _array_key(self):
        key = self.key
        if isinstance(key.token_ids, array):
            return key
        cached = self._array_cache
        if cached is None:
            # Share one native buffer across all endpoints of a planner spine,
            # rather than copying a whole prefix for every State comparison.
            if self._root is not None:
                raw = self._root._array_key().token_ids
                offset = self._start - self._root._start
                if offset:
                    raw = raw[offset:offset + len(self)]
            else:
                raw = array("q", key.token_ids[:len(self)])
            cached = RadixKey(raw, self.namespace, limit=len(self))
            object.__setattr__(self, "_array_cache", cached)
        return cached

    def _view(self, start, stop):
        result = type(self)(self._tokens, start, stop, self.namespace)
        object.__setattr__(result, "_root", self._root if self._root is not None else self)
        return result

    def __len__(self):
        return self._stop - self._start

    def prefix(self, stop):
        if type(stop) is not int or not 0 <= stop <= len(self):
            raise ValueError("Native prefix endpoint is outside its view")
        if stop == len(self):
            return self
        return self._view(self._start, self._start + stop)

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step != 1:
                raise ValueError("Native prefix slices must be contiguous")
            if start == 0:
                return self.prefix(stop)
            return self._view(self._start + start, self._start + max(start, stop))
        if type(index) is not int:
            raise TypeError("Native prefix indices must be integers")
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._tokens[self._start + index]

    def __iter__(self):
        for index in range(self._start, self._stop):
            yield self._tokens[index]

    def __reduce__(self):
        # Workers need the frozen range, not serving-thread matching caches or
        # another serialized copy of a list's temporary native-array adapter.
        return type(self), (self._tokens, self._start, self._stop, self.namespace)

    def lcp(self, other):
        if not isinstance(other, NativePrefix):
            raise TypeError("Native matching requires two native prefix views")
        if self.namespace != other.namespace:
            return 0
        if self._tokens is other._tokens and self._start == other._start:
            return min(len(self), len(other))
        left, right = self.key, other.key
        if type(left.token_ids) is not type(right.token_ids):
            left, right = self._array_key(), other._array_key()
        return left.match(right, page_size=1)

    def matches(self, other):
        return (isinstance(other, NativePrefix) and self.namespace == other.namespace
                and len(self) == len(other) and self.lcp(other) == len(self))

    def __eq__(self, other):
        if not isinstance(other, NativePrefix):
            return NotImplemented
        return self is other or self.matches(other)
