"""CPU tests. Run with PYTHONPATH=restormer python -m unittest discover -s tests."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from compositional.data import cases, degrade, observations
from compositional.__main__ import train, test as run_evaluation
from compositional.baselines import compare
from compositional.evaluate import aggregate, evaluate, retention, route_changes
from compositional.routing import describe, gain_db, joint_features
from compositional.train import collect_states, initialize, learn_stage, load_stage, save_stage


class CompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.files = []
        for i in range(4):
            path = Path(self.temp.name) / f"{i}.png"
            rgb = np.random.default_rng(i).integers(0, 256, (23, 25, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(path)
            self.files.append(path)
        self.args = SimpleNamespace(
            seed=7,
            size=16,
            steps=2,
            batch=2,
            head_steps=3,
            rank_weight=0.1,
            lr=0.001,
            states=2,
            device="cpu",
            levels=[1],
            threshold=0.0,
            tiny=True,
        )
        self.system, self.config = initialize(None, True, "cpu")

    def learn(self, names):
        for task in names:
            learn_stage(self.system, task, [self.files["NBL".index(task)]], self.args)

    def test_single_training_and_ordered_test(self):
        x = torch.full((3, 16, 16), 0.5)
        gen = torch.Generator().manual_seed(123)
        torch.testing.assert_close(degrade(x, "B", 1.5, gen), x)
        torch.testing.assert_close(degrade(x, "L", 2.0, gen), x.square())
        with self.assertRaises(ValueError):
            degrade(x, "BN", 1.0, gen)
        self.assertEqual(set(cases("NBL")), {"N", "B", "L", "NB", "BN", "NL", "LN", "BL", "LB"})

        def generate(tasks):
            return {
                row[1]: row[3] for row in observations(self.files[-1:], tasks, 16, [0], 8, "cpu")
            }

        before, after = generate("NB"), generate("NBL")
        for name in before:
            torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)
        self.assertFalse(torch.equal(before["NB"], before["BN"]))

    def test_features_and_psnr_gain(self):
        x = torch.rand(2, 3, 16, 16)
        y = torch.zeros_like(x)
        feat = joint_features(y, x)
        self.assertEqual(feat.shape, (2, 81))
        torch.testing.assert_close(feat[:, 54:], describe(-x))
        torch.testing.assert_close(gain_db(x, x / 2, y), torch.full((2,), 6.0206))
        self.assertTrue(torch.isfinite(gain_db(y, x, y)).all())
        self.assertTrue((gain_db(y, x, y) < 0).all())

    def test_embedding_matches_original_hook(self):
        model = self.system.model
        x = torch.rand(2, 3, 16, 16)
        hidden = []
        handle = model.encoder_level1[-1].register_forward_hook(
            lambda m, inp, out: hidden.append(out)
        )
        model(x, adapter_id=-1)
        handle.remove()
        f = hidden[0].flatten(2)
        expected = F.normalize(torch.cat((F.normalize(f.mean(2)), F.normalize(f.std(2))), dim=1))
        torch.testing.assert_close(model.prototype_embedding(x), expected)

    def test_paired_states_use_same_old_expert_and_target(self):
        self.learn("NB")
        x, y = torch.rand(2, 3, 16, 16), torch.rand(2, 3, 16, 16)
        pairs, targets, proto = collect_states(self.system, [(x, y)])
        self.assertEqual(pairs.shape, (4, 2, 81))
        for side, image in enumerate([x, y]):
            z = self.system.restore(image, "N")
            torch.testing.assert_close(pairs[2:, side], joint_features(image, z))
            torch.testing.assert_close(
                targets[2:, side], gain_db(z, self.system.restore(z, "B"), y)
            )
        torch.testing.assert_close(proto.norm(), torch.tensor(1.0))

    def test_freeze_resume_and_reversed_order(self):
        self.learn("NL")
        x = torch.rand(1, 3, 16, 16)
        old = {task: self.system.restore(x, task) for task in self.system.tasks}
        heads = {k: v.clone() for k, v in self.system.heads.state_dict().items()}
        protos = self.system.prototypes.clone()
        self.learn("B")
        for task, reference in old.items():
            torch.testing.assert_close(self.system.restore(x, task), reference, atol=0, rtol=0)
        for k, tensor in heads.items():
            self.assertTrue(torch.equal(tensor, self.system.heads.state_dict()[k]))
        self.assertTrue(torch.equal(protos, self.system.prototypes[:2]))
        self.assertFalse(any(p.requires_grad for p in self.system.parameters()))
        path = Path(self.temp.name) / "state.pt"
        save_stage(self.system, self.config, path, {})
        model, _ = load_stage(path, "cpu")
        self.assertEqual(model.tasks, "NLB")
        for task in "NLB":
            torch.testing.assert_close(model.restore(x, task), self.system.restore(x, task))
        with self.assertRaises(ValueError):
            self.learn("N")

    def test_blind_threshold_skip_repeat_and_padding(self):
        self.learn("N")
        x = torch.rand(1, 3, 13, 25)
        self.assertEqual(self.system.predict(x)[1:], ("N", None))
        head = self.system.heads["N"]["full"]
        self.assertEqual(head.inv_scale[54:].count_nonzero(), 0)
        self.learn("BL")
        for task, gain in zip("NBL", [10.0, 0.0, 1.0]):
            head = self.system.heads[task]["full"]
            head.mlp[-1].weight.zero_()
            head.mlp[-1].bias.fill_(gain)
        with patch.object(self.system, "ranking", return_value=list("NBL")), patch.object(
            self.system, "restore", wraps=self.system.restore
        ) as restore:
            stopped, path, score = self.system.predict(x, threshold=1.0)
            self.assertEqual((path, score, restore.call_count), ("N", 1.0, 1))
            self.assertEqual(stopped.shape, x.shape)
            restore.reset_mock()
            out, path, score = self.system.predict(x, threshold=0.0)
            self.assertEqual((path, score, restore.call_count), ("NL", 1.0, 2))
            self.assertEqual(out.shape, x.shape)

    def test_forgetting_and_inference_agree(self):
        self.learn("NB")
        rows = evaluate(self.system, self.files[-1:], self.args)
        self.learn("L")
        rows += evaluate(self.system, self.files[-1:], self.args)
        summary = aggregate(rows)
        controls = [r for r in retention(summary) if r["method"].startswith("known_")]
        self.assertEqual(len(controls), 6)
        self.assertTrue(all(r["forgetting_db"] == 0 for r in controls))
        changes = route_changes(rows)
        self.assertEqual(len(changes), 8)
        for r in changes:
            self.assertIn(r["unchanged_delta_db"], (None, 0.0))
            self.assertLessEqual(r["used_new"], r["switched"])
        full = [r for r in rows if r["stage"] == "NBL" and r["method"] == "full"]
        self.assertEqual(len(full), 9)
        inputs = observations(self.files[-1:], "NBL", 16, [1], 10007, "cpu")
        for row, (_, case, _, x, _) in zip(full, inputs):
            self.assertEqual(row["case"], case)
            self.assertEqual(row["route"], self.system.predict(x)[1])
        self.assertTrue(any(r["method"] == "oracle_pair" for r in summary))

    def test_confirmation_can_veto_adapter_without_executing_it(self):
        self.learn("NBL")
        x = torch.rand(1, 3, 16, 16)
        for heads in self.system.heads.values():
            heads["full"].mlp[-1].weight.zero_()
            heads["full"].mlp[-1].bias.fill_(-1)
        with patch.object(self.system, "ranking", return_value=list("LBN")), patch.object(
            self.system, "restore", wraps=self.system.restore
        ) as restore:
            self.assertEqual(self.system.predict(x)[1], "L")
            restore.reset_mock()
            self.assertEqual(self.system.predict(x, confirm_gain=True)[1], "N")
            self.assertEqual(restore.call_count, 1)
        self.args.confirm_gain = self.args.routing_only = True
        rows = evaluate(self.system, self.files[-1:], self.args)
        self.assertEqual({r["method"] for r in rows}, {"input", "rwf", "full", "confirmed"})
        self.assertTrue(all(r["route"] == "N" for r in rows if r["method"] == "confirmed"))

    def test_resume_without_prior_images_and_reject_data_overlap(self):
        root = Path(self.temp.name)
        folder = root / "current"
        folder.mkdir()
        out = root / "run"
        self.files[0].rename(folder / "image.png")
        args = self.args
        args.train_dir, args.out = folder, out
        args.weights = args.resume = args.limit = None
        args.next_task = "N"
        train(args)
        args.tiny, args.resume, args.next_task = False, out / "N.pt", "B"
        with self.assertRaisesRegex(ValueError, "reused"):
            train(args)
        # Replace the only file in the new task's folder. No historical data is available.
        self.files[1].replace(folder / "image.png")
        train(args)
        args.test_dir, args.checkpoints = folder, [out / "NB.pt"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            run_evaluation(args)
        self.assertTrue((out / "NB.pt").exists())

    def test_sequential_and_joint_use_same_test_cases(self):
        self.args.order, self.args.weights = "NLB", None
        rows = compare(self.files[:3], self.files[3:], self.args)
        final = [r for r in rows if r["stage"] == "NLB"]
        for method in ("sequential", "joint"):
            self.assertEqual([r["case"] for r in final if r["method"] == method], cases("NLB"))
        self.assertEqual(len(rows), 1 + 4 + 9 + 9)

    def test_negative_rate_and_retention(self):
        rows = [
            dict(
                stage="NB",
                method="full",
                case="BN",
                psnr=25.0,
                ssim=0.9,
                calls=2 if g is not None else 1,
                second_db=g,
            )
            for g in (-1.0, 2.0, None, None)
        ]
        rows += [dict(rows[0], stage="NBL", psnr=24.0)]
        summary = aggregate(rows)
        self.assertEqual(summary[0]["negative_rate"], 0.5)
        self.assertEqual(summary[0]["calls"], 1.5)
        self.assertEqual(
            retention(summary),
            [dict(stage="NBL", method="full", case="BN", delta_db=-1.0, forgetting_db=1.0)],
        )


if __name__ == "__main__":
    unittest.main()
