import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import scripts.kaggle_bridge as bridge

class KaggleBridgeTests(unittest.TestCase):
    def test_prepare_emits_private_cpu_metadata_without_data(self):
        with tempfile.TemporaryDirectory() as td, patch.object(bridge,'BRIDGE_ROOT',Path(td)):
            folder=bridge.prepare('eda','sample_user','plant-eda',dataset='org/plant-village')
            meta=json.loads((folder/'kernel-metadata.json').read_text(encoding='utf8'))
            self.assertEqual(meta['id'],'sample_user/plant-eda'); self.assertTrue(meta['is_private'])
            self.assertFalse(meta['enable_gpu']); self.assertEqual(meta['dataset_sources'],['org/plant-village'])
            self.assertEqual(len(list(folder.iterdir())),2)
            with self.assertRaises(FileExistsError): bridge.prepare('eda','sample_user','plant-eda')
    def test_prepare_rejects_path_traversal_and_unknown_notebook(self):
        with tempfile.TemporaryDirectory() as td, patch.object(bridge,'BRIDGE_ROOT',Path(td)):
            with self.assertRaises(ValueError): bridge.prepare('eda','../x','slug')
            with self.assertRaises(ValueError): bridge.prepare('missing','user','slug')
    def test_dry_run_validates_local_package_without_invoking_kaggle(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            metadata={'id':'u/sample-notebook','title':'Sample Notebook','code_file':'n.ipynb',
                      'language':'python','kernel_type':'notebook','is_private':True,
                      'enable_gpu':False,'enable_internet':False,'dataset_sources':[],
                      'competition_sources':[],'kernel_sources':[]}
            (folder/'kernel-metadata.json').write_text(json.dumps(metadata))
            (folder/'n.ipynb').write_text(json.dumps({'nbformat':4,'cells':[
                {'cell_type':'code','source':['value = 1\n']}]}))
            with patch.object(bridge,'run_cli') as run:
                self.assertEqual(bridge.main(['dry-run','--folder',str(folder)]),0)
                run.assert_not_called()
    def test_dry_run_refuses_unexpected_dataset_files(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            metadata={'id':'u/sample-notebook','title':'Sample Notebook','code_file':'n.ipynb',
                      'language':'python','kernel_type':'notebook','is_private':True,
                      'enable_gpu':False,'enable_internet':False,'dataset_sources':[],
                      'competition_sources':[],'kernel_sources':[]}
            (folder/'kernel-metadata.json').write_text(json.dumps(metadata))
            (folder/'n.ipynb').write_text(json.dumps({'nbformat':4,'cells':[]}))
            (folder/'large.zip').write_bytes(b'data')
            self.assertEqual(bridge.main(['dry-run','--folder',str(folder)]),2)

    def test_remote_lookup_matches_exact_title_and_returns_real_ref(self):
        with patch.object(bridge, 'query_cli', side_effect=[
            (0, json.dumps([{'ref':'phamvandong/plantvillage-eda-fast-sprint03-1',
                             'title':'PlantVillage EDA FAST Sprint03_1', 'lastRunTime':'recent'}]), ''),
            (0, 'KernelWorkerStatus.ERROR\n', ''),
        ]) as query:
            self.assertEqual(bridge.inspect_remote('phamvandong', 'PlantVillage EDA FAST Sprint03_1'), 0)
            self.assertEqual(query.call_args_list[1].args[0][-1],
                             'phamvandong/plantvillage-eda-fast-sprint03-1')

    def test_remote_lookup_rejects_ambiguous_titles(self):
        with patch.object(bridge, 'query_cli', return_value=(0, json.dumps([
            {'ref':'owner/first','title':'Exact title'}, {'ref':'owner/second','title':'Exact title'}]), '')):
            with self.assertRaisesRegex(RuntimeError, 'found 2'):
                bridge.inspect_remote('owner', 'Exact title')

    def test_package_rejects_title_id_slug_conflict(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            (folder/'kernel-metadata.json').write_text(json.dumps({
                'id':'u/sprint-02', 'title':'PlantVillage EDA FAST Sprint03_1',
                'code_file':'n.ipynb','language':'python','kernel_type':'notebook',
                'is_private':True,'enable_gpu':False,'enable_internet':False,
                'dataset_sources':[],'competition_sources':[],'kernel_sources':[]}))
            (folder/'n.ipynb').write_text(json.dumps({'nbformat':4,'cells':[]}))
            with self.assertRaisesRegex(ValueError, 'title does not resolve'):
                bridge.validate_package(folder)
    def test_push_requires_explicit_upload_confirmation(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td); (folder/'kernel-metadata.json').write_text('{}'); (folder/'n.ipynb').write_text('{}')
            self.assertEqual(bridge.main(['push','--folder',str(folder)]),2)

if __name__=='__main__': unittest.main()
