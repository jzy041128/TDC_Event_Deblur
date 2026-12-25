import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from torch.utils.data import DataLoader

from data.dataset import SynchronizedFlips
from utils.training_state import atomic_save, build_schedule, resume_best, resume_schedule, save_epoch
from utils.validation import validate, validation_options


def config(name):
    path = Path(__file__).resolve().parents[1] / "configs" / f"train_reblur_localst2ca_{name}_4gpu.yml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class TrainingPolicyTests(unittest.TestCase):
    def test_legacy_validation_defaults(self):
        cfg = {"datasets": {"val": {}}}
        opt, protocol = validation_options(cfg)
        self.assertEqual(protocol["mode"], "crop")
        self.assertEqual(opt["patch_size"], 256)
        self.assertFalse(opt["random_crop"])
        cfg["datasets"]["val"]["patch_size"] = None
        self.assertEqual(validation_options(cfg)[1]["mode"], "full")

    def test_only_representation_changes(self):
        a, b = config("scer"), config("linear")
        self.assertNotEqual(a.pop("name"), b.pop("name"))
        for split in ("train", "val"):
            root = a["datasets"][split].pop("dataroot")
            self.assertEqual(b["datasets"][split].pop("dataroot"),
                             root.replace("/REBlur/", "/REBlur_voxel6_linear/"))
        self.assertEqual(a, b)
        self.assertIsNone(a["path"]["resume_state"])
        self.assertTrue(a["path"]["pretrain_model"].endswith("/best.pth"))
        self.assertIsNone(validation_options(a)[0]["patch_size"])

    def test_cosine_resume(self):
        options = dict(config("scer")["train"], num_epochs=2, max_train_steps=3)

        def start():
            x = torch.nn.Parameter(torch.ones(1))
            opt = torch.optim.AdamW([x], lr=options["learning_rate"])
            schedule, steps = build_schedule(opt, options, 10)
            self.assertEqual(steps, 3)
            return x, opt, schedule

        def run(x, opt, schedule):
            for _ in range(3):
                opt.zero_grad()
                x.square().sum().backward()
                opt.step()
                schedule.step()

        x, opt, schedule = start()
        run(x, opt, schedule)
        with tempfile.TemporaryDirectory() as root:
            save_epoch(dict(epoch=1, optimizer_state_dict=opt.state_dict(), x=x.detach(),
                            best_psnr=-float("inf")), root, schedule, 3, 3, {}, None, 31.34567)
            state = torch.load(Path(root) / "latest.pth", weights_only=False)
            run(x, opt, schedule)
            y, other, resumed = start()
            y.detach().copy_(state["x"])
            other.load_state_dict(state["optimizer_state_dict"])
            self.assertEqual(resume_schedule(resumed, state, 3), 3)
            run(y, other, resumed)
            self.assertTrue(torch.equal(x, y))
            self.assertEqual(resumed.state_dict(), schedule.state_dict())
            self.assertEqual(other.param_groups[0]["lr"], 1e-7)
            with self.assertRaises(ValueError):
                resume_schedule(resumed, state, 4)
            with self.assertRaises(ValueError):
                resume_schedule(None, state, 3)
            self.assertEqual(build_schedule(opt, {}, 8), (None, 8))

    def test_only_strict_improvement_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            best, epoch = -float("inf"), None
            for i, score in enumerate([None, 32.123456, 32.123456, 30.0], 1):
                best, epoch = save_epoch(dict(epoch=i, best_psnr=best), p, None, i, 1,
                                         {"mode": "full"}, epoch, score)
                if i == 1:
                    self.assertFalse((p / "best.pth").exists())
            self.assertEqual(torch.load(p / "best.pth", weights_only=False)["epoch"], 2)
            latest = torch.load(p / "latest.pth", weights_only=False)
            self.assertEqual(latest["epoch"], 4)
            (p / "train_log.txt").write_text("Pred PSNR: 33.00 dB")
            self.assertEqual(resume_best(latest, p, {"mode": "full"}), (32.123456, 2))
            self.assertEqual(resume_best({}, p, {}), (33.0, None))
            with self.assertRaises(ValueError):
                resume_best(latest, p, {"mode": "crop"})
            with patch("torch.save", side_effect=OSError):
                with self.assertRaises(OSError):
                    atomic_save({}, p / "latest.pth")
            self.assertEqual(torch.load(p / "latest.pth", weights_only=False)["epoch"], 4)

    def test_full_tiled_metrics(self):
        class Identity(torch.nn.Module):
            def forward(self, blur, event):
                return blur

        cfg = config("scer")
        cfg["datasets"]["val"]["patch_size"] = 8
        opt, direct = validation_options(cfg)
        self.assertIsNone(opt["patch_size"])
        cfg["validation"].update(tile_size=12, tile_overlap=4)
        _, tiled = validation_options(cfg)
        loader = DataLoader([dict(blur=torch.full((3, 17, 20), 0.5), gt=torch.zeros(3, 17, 20),
                                  event=torch.zeros(6, 17, 20))])
        a = validate(Identity(), loader, "cpu", direct)
        self.assertEqual(a, validate(Identity(), loader, "cpu", tiled))
        self.assertAlmostEqual(a[1], 6.0206, places=4)

    def test_synchronized_flips(self):
        class Sample:
            def set_epoch(self, epoch):
                self.epoch = epoch

            def __getitem__(self, index):
                x = torch.arange(16).reshape(1, 4, 4)
                return dict(blur=x, gt=x + 10, event=torch.cat([x, -x]))

        ds = SynchronizedFlips(Sample(), dict(horizontal_flip=True, vertical_flip=True), 42)
        seen = set()
        for epoch in range(32):
            ds.set_epoch(epoch)
            sample = ds[0]
            x = sample["blur"]
            seen.add(x[0, 0, 0].item())
            self.assertTrue(torch.equal(x, ds[0]["blur"]))
            self.assertTrue(torch.equal(x + 10, sample["gt"]))
            self.assertTrue(torch.equal(torch.cat([x, -x]), sample["event"]))
        self.assertEqual(seen, {0, 3, 12, 15})
