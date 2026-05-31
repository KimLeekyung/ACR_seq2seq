import os
import random
import numpy as np
import torch
import argparse
import getpass
import socket
import shutil
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

from base import logger
from base.hparams import HParams

from base.audio_processor import AudioProcessor
from base.signal_processor import SignalProcessor
from base.utils import make_asset_dir


logger.logging_verbosity(1)


class BaseRun:
    def __init__(self, hparams_dir, args=None, **kwargs):
        if args is None:
            self.parser = argparse.ArgumentParser()
            self._base_args()
            self._task_specific_args()
            self.args = self.parser.parse_args()
        else:
            self.args = args

        self._load_config(hparams_dir)

        self._fix_random_seed()
        self._prepare_trainer_kwargs()
        self._set_devices()
        self._get_processors()
        self._get_logger()

        if self.args.train or self.args.test or self.args.test_mode == "test":
            self._get_data_loader()
        else:
            self.data_module = None

        self._get_model()
        self._set_callback()
        self._get_trainer()

        if self.args.train:
            self.trainer.fit(
                self.model,
                self.data_module,
                ckpt_path=self.kwargs["resume_from_checkpoint"],
            )
            self._save_best_ckpt()

        self._load_restored_model()
        if self.args.test_mode == "test":
            self._test_with_audio()
        if self.args.test:
            self.trainer.test(self.model, datamodule=self.data_module)
        if self.args.batch_processing:
            self._batch_processing()

    def _task_specific_args(self):
        pass

    def _base_args(self):
        self.parser.add_argument("--user", type=str, default=None)
        self.parser.add_argument(
            "--idx", type=int, help="experiment number", default=None
        )
        self.parser.add_argument(
            "--ngpus",
            type=str,
            default="all",
            help='"all" : user all gpu, "cpu": use cpu, "012" means [0,1,2]',
        )
        self.parser.add_argument(
            "--num_nodes", type=int, default=1, help="number of nodes"
        )
        self.parser.add_argument(
            "--seed", type=int, default=1, help="seed 999 not update data split"
        )
        self.parser.add_argument("--model_name", type=str, default=None)
        self.parser.add_argument("--label_type", type=str, default=None)
        self.parser.add_argument(
            "--audio_backend", type=str, default="madmom", help="audio backend api name"
        )
        self.parser.add_argument("--restore_epoch", type=str, default=None)
        self.parser.add_argument("--batch_size", type=int, default=None)
        self.parser.add_argument(
            "--train", default=True, type=lambda x: (str(x).lower() == "true")
        )
        self.parser.add_argument(
            "--test", default=True, type=lambda x: (str(x).lower() == "true")
        )
        self.parser.add_argument("--test_mode", type=str, default="test")
        self.parser.add_argument("--optim_name", type=str, default="adam")
        self.parser.add_argument("--sched_name", type=str, default=None)
        self.parser.add_argument(
            "--batch_processing",
            default=False,
            type=lambda x: (str(x).lower() == "true"),
        )
        self.parser.add_argument("--audio_dir", type=str, default=None)
        self.parser.add_argument("--save_dir", type=str, default=None)
        self.parser.add_argument("--best", action="store_true", help="load best model")
        self.parser.add_argument("--debug", action="store_true", help="debug mode")
        self.parser.add_argument(
            "--accelerator", type=str, help="accelerator name", default="ddp"
        )
        self.parser.add_argument(
            "--strategy", type=str, help="accelerator name", default="ddp"
        )
        self.parser.add_argument(
            "--precision",
            type=int,
            help="64(double), 32(full), or 16(half)",
            default=16,
        )
        self.parser.add_argument(
            "--amp_backend", type=str, help="engine breaker name", default="native"
        )
        self.parser.add_argument(
            "--save_top_k", type=int, help="save top k models", default=3
        )

    def _load_config(self, hparams_dir):
        if self.args.best:
            fname = "hparams_best.yaml"
        else:
            fname = "hparams.yaml"
        self.config = HParams.load(os.path.join(hparams_dir, fname))
        
    def _set_user(self):
        # user, host configuration
        self.username, self.hostname = getpass.getuser(), socket.gethostname()

        # user update
        if (self.args.user is not None) and (not self.args.best):
            self.username = self.args.user

    def _set_devices(self):
        if self.args.ngpus == "all":
            self.kwargs["ngpus"] = -1
            self.kwargs["device"] = torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu"
            )
            self.device = "gpu" if torch.cuda.is_available() else "cpu"
        elif self.args.ngpus == "cpu":
            self.kwargs["ngpus"] = 0
            self.kwargs["device"] = torch.device("cpu")
            self.device = "cpu"
        else:
            self.kwargs["ngpus"] = [int(i) for i in self.args.ngpus]
            self.kwargs["device"] = torch.device(
                "cuda:%d" % self.kwargs["ngpus"][0]
                if torch.cuda.is_available()
                else "cpu"
            )
            self.device = "gpu" if torch.cuda.is_available() else "cpu"

    def _prepare_trainer_kwargs(self):
        logger.info("experiment index : %d " % self.config.experiment["idx"])

        self.kwargs = {}
        self.kwargs["label_type"] = self.config.data_io["dataset"]["label_type"]
        self.kwargs["asset_path"] = os.path.join(
            self.config.data_io["path"][self.username][self.hostname]["asset"],
            self.config.experiment["model_name"],
            str(self.config.experiment["idx"]),
        )

        if self.args.restore_epoch is None:
            # default value
            self.args.restore_epoch = -1
        elif (
            self.args.restore_epoch.startswith("-")
            and self.args.restore_epoch[1:].isdecimal()
        ):
            self.args.restore_epoch = -1

        self.kwargs["restore_epoch"] = self.args.restore_epoch
        self.kwargs["debug"] = self.args.debug
        make_asset_dir(self.kwargs["asset_path"], self.args.restore_epoch, self.config)

        self.kwargs["best"] = self.args.best

        if self.args.restore_epoch != -1:
            self.kwargs["resume_from_checkpoint"] = os.path.join(
                self.kwargs["asset_path"],
                "model",
                f"checkpoint_epoch={self.args.restore_epoch}.ckpt",
            )
        elif os.path.exists(
            os.path.join(self.kwargs["asset_path"], "model", "last.ckpt")
        ):
            self.kwargs["resume_from_checkpoint"] = os.path.join(
                self.kwargs["asset_path"], "model", "last.ckpt"
            )
        else:
            self.kwargs["resume_from_checkpoint"] = None

    def _fix_random_seed(self):
        if self.args.seed > 0:
            torch.manual_seed(self.args.seed)
            torch.cuda.manual_seed_all(self.args.seed)
            np.random.seed(self.args.seed)
            random.seed(self.args.seed)
            pl.seed_everything(self.args.seed)

    def _get_processors(self):
        logger.info(
            "spectrogram type : %s"
            % self.config.data_io["preprocess"][self.kwargs["label_type"]]["spec_type"]
        )
        self.kwargs["signal_processor"] = SignalProcessor(self.config)
        self.kwargs["audio_processor"] = AudioProcessor(self.kwargs["device"])

    def _get_data_loader(self, hvd=None):
        self.data_module = pl.LightningDataModule()

    def _get_model(self):
        self.model = pl.LightningModule()

    def _get_logger(self):
        self.logger = TensorBoardLogger(self.kwargs["asset_path"], name="tensorboard")

    def _get_trainer(self):
        self.trainer = pl.Trainer(
            devices=self.kwargs["ngpus"] if self.device == "gpu" else 1,
            accelerator=self.device,
            strategy=self.args.strategy,
            num_nodes=self.args.num_nodes,
            precision="16-mixed" if self.args.precision == 16 else self.args.precision,
            logger=self.logger,
            callbacks=[self.checkpoint_callback, self.early_stop_callback],
            max_epochs=10000,
        )

    def _set_callback(self):
        self.checkpoint_callback = ModelCheckpoint(
            dirpath=os.path.join(self.kwargs["asset_path"], "model"),
            filename="checkpoint_{epoch:d}",
            verbose=True,
            save_last=True,
            save_top_k=self.args.save_top_k,
            monitor="val_loss",
            mode="min",
        )
        self.early_stop_callback = EarlyStopping(
            monitor="val_loss", min_delta=0.0, patience=10, verbose=True, mode="min"
        )

    def _save_best_ckpt(self):
        best_path = self.checkpoint_callback.best_model_path
        logger.info(f"save best model: {os.path.basename(best_path)}")
        shutil.copyfile(
            best_path, os.path.join(os.path.dirname(best_path), "best.ckpt")
        )
        try:
            ckpt = torch.load(best_path, map_location=self.kwargs["device"])
            torch.save(
                ckpt["state_dict"],
                os.path.join(os.path.dirname(best_path), "best_model.ckpt"),
            )
        except:
            logger.info("fail to save model ckpt")

    def _batch_processing(self):
        pass

    def _test_with_audio(self):
        pass

    def _load_restored_model(self):
        pass


if __name__ == "__main__":
    _run = BaseRun(hparams_dir=os.path.dirname(os.path.abspath(__file__)))
