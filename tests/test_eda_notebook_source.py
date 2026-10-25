import json
import unittest
from pathlib import Path


class EdaNotebookSourceTests(unittest.TestCase):
    def test_diagnostic_is_first_code_cell_and_fast_has_no_whole_dataset_hash(self):
        notebook = json.loads(Path('notebooks/01_dataset_eda.ipynb').read_text(encoding='utf-8'))
        code_cells = [cell for cell in notebook['cells'] if cell.get('cell_type') == 'code']
        diagnostic = ''.join(code_cells[0]['source'])
        self.assertIn("Path('/kaggle/input')", diagnostic)
        self.assertIn("PLANTVILLAGE_ROOT", diagnostic)
        self.assertIn('directory names only', diagnostic)
        self.assertIn('Nested directory candidate', diagnostic)
        scanner = ''.join(code_cells[1]['source'])
        self.assertIn('DATASET_NOT_ATTACHED', scanner)
        preferred = 'input_root / "datasets" / "abdallahalidev"'
        fallback = 'dataset_root / "plantvillage dataset" / "color"'
        self.assertIn(preferred, scanner)
        self.assertIn(fallback, scanner)
        self.assertLess(scanner.index('if _has_class_image_structure(preferred)'),
                        scanner.index('elif _has_class_image_structure(nested_fallback)'))
        self.assertIn("EDA_MODE = 'FAST'", scanner)
        self.assertIn('fast_inventory(DATASET_ROOT', scanner)
        self.assertNotIn('deep_scan(inventory', scanner.split('run_started', 1)[-1])

    def test_notebook_cells_compile_in_order(self):
        notebook = json.loads(Path('notebooks/01_dataset_eda.ipynb').read_text(encoding='utf-8'))
        for index, cell in enumerate(notebook['cells']):
            if cell.get('cell_type') == 'code':
                compile(''.join(cell.get('source', [])), f'01_dataset_eda.ipynb:{index}', 'exec')


if __name__ == '__main__':
    unittest.main()
