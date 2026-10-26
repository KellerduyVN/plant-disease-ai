import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from src.inference import predictor

class FakeModel:
    def __init__(self, values): self.values=values; self.seen=None
    def predict(self, batch, verbose=0): self.seen=batch; return np.asarray([self.values],dtype=float)

class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        (self.root/'cnn.keras').write_bytes(b'placeholder')
        (self.root/'class_names.json').write_text(json.dumps({'class_names':['Apple___healthy','Apple___scab'],'preprocessing':'cnn_0_1','input_shape':[224,224,3],'model_version':'0.1','dataset_version':'pv-test'}),encoding='utf8')
        self.image=Image.new('RGB',(20,10),(255,0,0))
        predictor._MODEL_CACHE.clear()
    def tearDown(self): self.tmp.cleanup(); predictor._MODEL_CACHE.clear()
    def test_predict_contract_and_top_k(self):
        model=FakeModel([0.2,0.8])
        with patch.object(predictor,'_load_model',return_value=model):
            result=predictor.predict(self.image,'cnn',top_k=2,model_dir=self.root)
        self.assertEqual(result['status'],'ok'); self.assertEqual(result['label'],'Apple___scab')
        self.assertEqual([x['label'] for x in result['top_k']],['Apple___scab','Apple___healthy'])
        self.assertEqual(model.seen.shape,(1,224,224,3)); self.assertAlmostEqual(float(model.seen.max()),1.0)
    def test_missing_weights(self):
        (self.root/'cnn.keras').unlink(); result=predictor.predict(self.image,'cnn',model_dir=self.root)
        self.assertEqual(result['status'],'error'); self.assertIsNone(result['label']); self.assertIn('weights not found',result['message'])
    def test_missing_and_invalid_metadata(self):
        (self.root/'class_names.json').unlink(); self.assertEqual(predictor.predict(self.image,'cnn',model_dir=self.root)['status'],'error')
        (self.root/'class_names.json').write_text('{bad',encoding='utf8'); self.assertIn('metadata',predictor.predict(self.image,'cnn',model_dir=self.root)['message'].lower())
    def test_unknown_preprocessing_or_mapping_is_rejected(self):
        payload={'class_names':['a','b'],'preprocessing':'rescale','model_version':'0.1','dataset_version':'pv-test'}; (self.root/'class_names.json').write_text(json.dumps(payload),encoding='utf8')
        self.assertEqual(predictor.predict(self.image,'cnn',model_dir=self.root)['status'],'error')
        payload['preprocessing']='cnn_0_1'; payload['class_to_index']={'b':0,'a':1}; (self.root/'class_names.json').write_text(json.dumps(payload),encoding='utf8')
        self.assertIn('class_to_index',predictor.predict(self.image,'cnn',model_dir=self.root)['message'])
    def test_corrupt_image_and_wrong_class_count(self):
        (self.root/'bad.jpg').write_text('not an image')
        self.assertEqual(predictor.predict(self.root/'bad.jpg','cnn',model_dir=self.root)['status'],'error')
        with patch.object(predictor,'_load_model',return_value=FakeModel([1.0])):
            result=predictor.predict(self.image,'cnn',model_dir=self.root)
        self.assertIn('dimension',result['message'])
    def test_missing_tensorflow_is_reported_without_fake_prediction(self):
        with patch.object(predictor,'_load_model',side_effect=RuntimeError('TensorFlow is unavailable; cannot load .keras weights in this environment')):
            result=predictor.predict(self.image,'cnn',model_dir=self.root)
        self.assertEqual(result['status'],'error'); self.assertIsNone(result['label']); self.assertIn('TensorFlow is unavailable',result['message'])
    def test_mobilenet_preprocessing(self):
        payload={'class_names':['healthy','sick'],'preprocessing':'mobilenetv2_minus1_1','model_version':'0.1','dataset_version':'pv-test'}; (self.root/'class_names.json').write_text(json.dumps(payload),encoding='utf8')
        (self.root/'cnn.keras').rename(self.root/'mobilenetv2.keras')
        model=FakeModel([0.9,0.1])
        with patch.object(predictor,'_load_model',return_value=model): predictor.predict(self.image,'mobilenetv2',model_dir=self.root)
        self.assertAlmostEqual(float(model.seen.min()),-1.0); self.assertAlmostEqual(float(model.seen.max()),1.0)

    def test_model_preprocessing_mismatch_is_rejected(self):
        payload={'class_names':['Apple___healthy','Apple___scab'],'preprocessing':'mobilenetv2_minus1_1','model_version':'0.1','dataset_version':'pv-test'}
        (self.root/'class_names.json').write_text(json.dumps(payload),encoding='utf8')
        model=FakeModel([0.9,0.1])
        with patch.object(predictor,'_load_model',return_value=model):
            result=predictor.predict(self.image,'cnn',model_dir=self.root)
        self.assertEqual(result['status'],'error')
        self.assertIn('preprocessing does not match',result['message'])

if __name__=='__main__': unittest.main()
