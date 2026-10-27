"""Compare explicit pre-rebind dispatch with the old code-selection contract."""

from dataclasses import asdict
from types import FunctionType
import unittest

from test_group_rows_key_rebind import GroupRowsKeyRebindTests as Fixture
from sglang.srt.mem_cache.full_factor import group_rows_pre_rebind, reclaim_group_reuse


class GroupSelectionTests(unittest.TestCase):
    def exercise(self, explicit):
        fixture = Fixture()
        fixture.setUp()
        fixture.store.group_rows_key_rebind = False
        old = FunctionType(group_rows_pre_rebind.group_rows.__code__, vars(reclaim_group_reuse))
        old.__kwdefaults__ = dict(group_rows_pre_rebind.group_rows.__kwdefaults__)
        def invoke():
            reuse = fixture.adapter._reclaim_reuse
            args = (fixture.adapter, "g", fixture.prefix, None, (), fixture.records,
                    fixture.costs, 0, 0)
            kwargs = dict(proven_summary_key=fixture.coverage.summary_by_key())
            return reuse.rows_for_group(*args, **kwargs) if explicit else old(reuse, *args, **kwargs)
        receipts = []
        with fixture.adapter.reclaim_reuse_scope(local_coverage=True):
            result = invoke()
        for event in ("same", "equal_new", "withdraw", "changed"):
            if event == "equal_new":
                fixture.fresh_weighted()
            if event == "changed":
                fixture.adapter._weighted_demand["g"] = ((48, 16, 3.0), (64, 16, 2.0))
            with fixture.adapter.reclaim_reuse_scope(local_coverage=True):
                reuse = fixture.adapter._reclaim_reuse
                if event == "withdraw":
                    change = fixture.coverage.delete({"low"}, track_summary=True)
                    fixture.records.pop()
                    del fixture.store.records["low"]
                    reuse.local.summary_changes["g"] = change
                actual = invoke()
                self.assertFalse(reuse.key_rebind)
                receipts.append((event, asdict(actual), dict(fixture.adapter._stats),
                                 reuse.groups["g"][0][2] is fixture.weighted))
                if event in ("same", "equal_new", "withdraw"):
                    self.assertIs(actual, result)
        return receipts

    def test_explicit_off_preserves_old_rows_and_counters(self):
        original = reclaim_group_reuse.ReclaimGroupReuse.group_rows
        self.assertEqual(self.exercise(False), self.exercise(True))
        self.assertIs(reclaim_group_reuse.ReclaimGroupReuse.group_rows, original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
