import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation import evaluate
from src.toolkit import collect, postprocess, boundary_metrics


class ResearchTests(unittest.TestCase):
    def test_known_confusion_matrix(self):
        predicted = Image.fromarray(np.array([[255,255],[0,0]],dtype=np.uint8))
        truth = Image.fromarray(np.array([[255,0],[255,0]],dtype=np.uint8))
        metric, error = evaluate(predicted,truth)
        self.assertEqual([metric[k] for k in ['tp','fp','fn','tn']],[1,1,1,1])
        self.assertEqual(metric['dice'],.5)
        self.assertAlmostEqual(metric['iou'],1/3)
        self.assertEqual(error.size,(2,2))

    def test_empty_and_invalid_reference(self):
        empty=Image.fromarray(np.zeros((4,4),dtype=np.uint8))
        self.assertEqual(evaluate(empty,empty)[0]['dice'],1.)
        self.assertIsNone(evaluate(empty,empty)[0]['precision'])
        for reference in [Image.new('RGB',(4,4)),Image.new('L',(5,5)),Image.new('L',(4,4),17)]:
            with self.assertRaises(ValueError):evaluate(empty,reference)

    def test_zip_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'bad.zip'
            for name in ['../escape.png','/absolute.png','C:/drive.png','..\\escape.png']:
                with zipfile.ZipFile(path,'w') as archive:archive.writestr(name,b'bad')
                with self.assertRaises(ValueError):collect([path],Path(temporary)/'out')

    def test_postprocess_and_boundaries(self):
        values=np.zeros((20,20),dtype=np.uint8);values[3:15,3:15]=255;values[6:8,6:8]=0;values[18,18]=255
        mask=Image.fromarray(values)
        result=np.asarray(postprocess(mask,True,True,10))
        self.assertEqual(result[6,6],255)
        self.assertEqual(result[18,18],0)
        metrics=boundary_metrics(mask,mask)
        self.assertEqual(metrics['hd95_px'],0.)
        self.assertEqual(metrics['boundary_iou'],1.)


if __name__=='__main__':unittest.main()
