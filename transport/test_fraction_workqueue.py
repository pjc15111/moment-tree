"""Exercise the real Work Queue payload without starting Slurm or a network manager."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from threading import Lock
import unittest
from unittest.mock import Mock, patch

from lord.submission.executor import Executor, SlurmProvider, slurm_executor
from parsl.executors.workqueue import exec_parsl_function
from parsl.serialize import deserialize

from fraction_lord import POOL, trial


class PayloadTest(unittest.TestCase):
    def test_trial(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, SLURM_JOB_ID="stub"):
            root = Path(tmp)
            with patch.object(SlurmProvider, "execute_wait", return_value=(0, "", "")):
                worker = slurm_executor(POOL, "test", True, "true")
            worker._chosen_port = 12345
            worker.initialize_scaling()
            self.assertIn("--cores 32 --memory 131072", worker.worker_command)
            worker.function_data_dir = tmp
            worker.tasks_lock = Lock()
            worker.submit_process = Mock()
            driver = Executor(root)
            driver.kernel = Mock()
            driver.kernel.submit.side_effect = lambda fn, **kw: worker.submit(
                fn, kw["app_kwargs"]["parsl_resource_specification"],
                *kw["app_args"], **kw["app_kwargs"])
            driver.pools[POOL.label] = POOL
            log = root / "0001.jsonl"
            (root / "fraction.py").write_text(
                "from pathlib import Path\n"
                "Path('0001.jsonl').write_text('{\"task\":1,\"event\":\"smoke\"}')\n")
            from contextlib import chdir
            with chdir(root):
                driver.submit(trial, sys.executable, tmp, log, True)
            task = worker.task_queue.get(timeout=5)
            self.assertEqual((task.cores, task.memory, task.disk, task.gpus), (1,4096,128,0))
            self.assertEqual(task.running_time_min, 4500)
            files = [Path(f).name for f in (task.map_file, task.function_file, task.result_file)]
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent))
            subprocess.run([sys.executable, exec_parsl_function.__file__, *files],
                           cwd=Path(task.map_file).parent, env=env, timeout=15, check=True)
            self.assertIsNone(deserialize(Path(task.result_file).read_bytes()))
            self.assertTrue(log.exists())


if __name__ == "__main__":
    unittest.main()
