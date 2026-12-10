"""CPU checks for input isolation and exact minibatch order on resume."""
import unittest
from pathlib import Path

from stage2.train import ROOT, sample_order, settings


class TrainingChecks(unittest.TestCase):
    def test_epoch_contains_each_training_image_once(self):
        samples = list(sample_order(40, 0, 4000))
        for start in range(0, 4000, 40):
            self.assertEqual(set(i for _, i in samples[start:start + 40]), set(range(40)))

    def test_resume_keeps_exact_training_order(self):
        samples = list(sample_order(40, 0, 4000))
        self.assertEqual(samples[93:], list(sample_order(40, 93, 4000)))

    def test_original_split_and_rank_parameters(self):
        rows, config = settings(ROOT, rank=16, steps=1000)
        self.assertEqual(len(rows), 40)
        self.assertTrue(all(r['split'] == 'train' for r in rows))
        self.assertEqual(config['alpha'], config['rank'])
        self.assertEqual(config['batch_size'], 1)
        self.assertTrue(config['gradient_checkpointing'])
        self.assertEqual(config['mixed_precision'], 'fp16')


if __name__ == '__main__':
    unittest.main()
