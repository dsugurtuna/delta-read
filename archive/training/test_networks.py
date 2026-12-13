"""Optional CPU checks for the 3D pipeline, independent of CT or weight downloads."""

import unittest

import numpy as np
import torch

from delta_read import summarize

from . import aeropath as ap


class NetworkChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_sparse_training_to_slabs(self):
        shape = (32, 32, 32)
        rng = np.random.default_rng(42)
        y = np.zeros(shape, dtype=np.uint8)
        y[:, 13:18, 14:19] = 1
        sample = ap.VolumeSample(
            "phantom",
            rng.random(shape, dtype=np.float32),
            y,
            np.ones_like(y),
            0.001,
            0.03,
        )
        mask = ap.build_sparse_slab_mask(shape, 0.5, 8, rng)
        dev = torch.device("cpu")
        staged = ap.stage_samples_on_device([sample], [mask], dev)
        model = ap.build_resunet3d()
        self.assertEqual(sum(t.numel() for t in model.parameters()), 1205727)
        model, _ = ap.train_sparse_3d_model(
            model, staged, device=dev, steps=2, batch_size=2, patch_size=shape
        )
        pred = ap.predict_full_volume(model, sample, dev, shape)
        self.assertEqual(pred.shape, shape)
        self.assertTrue(np.all(np.isfinite(pred)))
        rec = ap.build_slab_records([sample], [pred], [sample.ct])[0]
        computed, _ = summarize(pred, sample.ct, spacing=(1, 1, 1))
        for key, arr in computed.items():
            np.testing.assert_allclose(arr, rec[key], atol=1e-6)

    def test_unread_gradients(self):
        z = torch.randn(1, 2, 8, 8, 8, requires_grad=True)
        mask = torch.zeros_like(z[:, :1])
        mask[:, :, :3] = 1
        loss = ap.MaskedSlabDiceBCELoss()(z, torch.ones_like(mask), mask)
        loss.backward()
        self.assertEqual(float(z.grad[:, :, 3:].abs().max()), 0)
        self.assertGreater(float(z.grad[:, :, :3].abs().sum()), 0)

    def test_swin_constructor(self):
        m, _ = ap.build_ssl_swin_unetr3d()
        self.assertEqual(sum(t.numel() for t in m.parameters()), 62186708)
