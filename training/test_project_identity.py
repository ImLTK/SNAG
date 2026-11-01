"""Resume identity must ignore generated environments and bind source changes."""

import tempfile
import unittest
from pathlib import Path

from run_task import project_python_hashes


class ProjectIdentityTests(unittest.TestCase):
    def test_virtual_environment_and_cache_are_excluded(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            root = Path(temporary)
            (root / 'src').mkdir()
            (root / '.venv' / 'lib').mkdir(parents=True)
            (root / '__pycache__').mkdir()
            (root / 'run_task.py').write_text('value = 1\n')
            (root / 'src' / 'model.py').write_text('value = 2\n')
            (root / '.venv' / 'lib' / 'dependency.py').write_text('value = 3\n')
            (root / '__pycache__' / 'generated.py').write_text('value = 4\n')
            before = project_python_hashes(root)
            self.assertEqual(set(before), {'run_task.py', 'src/model.py'})
            (root / '.venv' / 'lib' / 'dependency.py').write_text('changed\n')
            self.assertEqual(project_python_hashes(root), before)
            (root / 'src' / 'model.py').write_text('changed\n')
            self.assertNotEqual(project_python_hashes(root), before)


if __name__ == '__main__':
    unittest.main()
