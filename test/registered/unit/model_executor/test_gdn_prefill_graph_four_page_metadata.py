import unittest

import torch

from sglang.srt.model_executor.gdn_prefill_graph import GDNPrefillGraphMetadata
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestGDNPrefillGraphFourPageMetadata(unittest.TestCase):
    def test_four_page_metadata_allocates_and_fills(self):
        metadata = GDNPrefillGraphMetadata.allocate(
            capacity=64,
            max_requests=1,
            device="cpu",
            capture_max_pages=4,
        )
        pages = torch.tensor([[3, 5, 7, 9]], dtype=torch.int32)

        metadata.fill(
            lengths=(64,),
            state_indices=torch.tensor([2], dtype=torch.long),
            prefix_lengths=(0,),
            capture_pages=pages,
        )

        self.assertEqual(metadata.capture_pages.shape, (1, 4))
        self.assertTrue(torch.equal(metadata.capture_pages, pages))


if __name__ == "__main__":
    unittest.main()
