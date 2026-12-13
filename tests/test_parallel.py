import sys
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux runner")
class ParallelTest(unittest.TestCase):
    def test_parallel_and_conflicts(self):
        from table1_jobs import dataset_locks
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            both = ["cifar100", "places"]
            with dataset_locks(root, ["places"]):
                with self.assertRaises(SystemExit):
                    with dataset_locks(root, both):
                        self.fail("report must not overlap training")
                with dataset_locks(root, ["cifar100"]):
                    for ds in both:
                        with self.assertRaises(SystemExit):
                            with dataset_locks(root, [ds]):
                                self.fail("duplicate writer")
            with dataset_locks(root, both):
                self.assertTrue((root/".places.lock").exists())

    def test_failure_isolation(self):
        from table1_jobs import dataset_locks
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with dataset_locks(root, ["cifar100"]):
                with self.assertRaises(RuntimeError):
                    with dataset_locks(root, ["places"]):
                        raise RuntimeError("interrupted")
                with dataset_locks(root, ["places"]):
                    with self.assertRaises(SystemExit):
                        with dataset_locks(root, ["cifar100"]):
                            self.fail("unrelated lock released")
