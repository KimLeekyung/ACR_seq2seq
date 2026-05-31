import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any

from base.metrics import get_metric
from base.modules import BaseModule
from base.utils import logger
from full_train.model import ChordTransformer
from full_train.dataset import LABEL_DICT


class MusicModule(BaseModule):
    def __init__(
        self,
        model_config: Dict[str, Any],
        opt_config: Dict[str, Any],
        lr_config: Dict[str, Any],
        metric_config: Dict[str, Any],
        **kwargs,
    ):
        super().__init__(
            model_config,
            opt_config,
            lr_config,
            metric_config=metric_config,
            criterion=self.configure_criterions(),
            **kwargs,
        )

        self.save_hyperparameters()
        self.kwargs = kwargs

    def configure_model(self):
        return ChordTransformer(**self.model_config)

    def configure_metrics(self):
        metrics = dict()
        kwargs = {"task": "multiclass", "num_classes": len(LABEL_DICT)}
        for k in self.metric_config["metrics"]:
            metrics[f"train_{k}"] = get_metric(k, **kwargs)
            metrics[f"val_{k}"] = get_metric(k, **kwargs)
            metrics[f"test_{k}"] = get_metric(k, **kwargs)
        return nn.ModuleDict(metrics)

    def configure_criterions(self):
        return nn.CrossEntropyLoss(ignore_index=LABEL_DICT["<pad>"])

    def forward(self, **inputs):
        return self.model(**inputs)

    def step(self, batch, stage):
        batch["spec_seq"] = self.signal_processor(batch.pop("waveform")).permute(0, 2, 1)
        batch["dec_seq"] = batch.pop("chord_seq")
        results = self.forward(**batch)
        logits = results["logits"][:, :-1]
        logits = logits.reshape(-1, logits.size(-1))

        labels = batch["dec_seq"][:, 1:].reshape(-1)

        loss = self.criterion(logits, labels)
        for k in self.metric_config["metrics"]:
            self.metrics[f"{stage}_{k}"](logits, labels)

        return loss

    def training_step(self, batch, *args, **kwargs):
        loss = self.step(batch, stage="train")

        # log lr
        self.training_step_outputs.append(loss.item())
        self.log("lr", self.trainer.optimizers[0].param_groups[0]["lr"], logger=True, prog_bar=False)
        return loss

    def on_train_epoch_end(self):
        keys = [k for k in self.metrics.keys() if "train" in k]
        for k in keys:
            metric = self.metrics[k].compute()
            self.log(k, metric, logger=True, sync_dist=True, prog_bar=False)
            logger.info(f"{k}/{self.current_epoch} epoch: {metric}")
            self.metrics[k].reset()

        avg_loss = np.mean(self.training_step_outputs)
        self.log("train_loss", avg_loss, logger=True, sync_dist=True, prog_bar=False)
        logger.info(f"train_loss/{self.current_epoch} epoch: {avg_loss}")

        self.training_step_outputs.clear()

    def validation_step(self, batch, *args, **kwargs):
        loss = self.step(batch, stage="val")
        self.validation_step_outputs.append(loss.item())
        return loss

    def on_validation_epoch_end(self):
        keys = [k for k in self.metrics.keys() if "val" in k]
        for k in keys:
            metric = self.metrics[k].compute()
            self.log(k, metric, logger=True, sync_dist=True, prog_bar=False)
            logger.info(f"{k}/{self.current_epoch} epoch: {metric}")
            self.metrics[k].reset()

        avg_loss = np.mean(self.validation_step_outputs)
        self.log("val_loss", avg_loss, logger=True, sync_dist=True, prog_bar=False)
        logger.info(f"val_loss/{self.current_epoch} epoch: {avg_loss}")

        self.validation_step_outputs.clear()

    def test_step(self, batch, *args, **kwargs):
        loss = self.step(batch, stage="test")
        return loss

    def on_test_epoch_end(self):
        keys = [k for k in self.metrics.keys() if "test" in k]
        for k in keys:
            metric = self.metrics[k].compute()
            self.log(k, metric, logger=True, sync_dist=True, prog_bar=False)
            logger.info(f"{k}/{self.current_epoch} epoch: {metric}")
            self.metrics[k].reset()

        if self.test_step_outputs:
            avg_loss = np.mean(self.test_step_outputs)
            self.log("test_loss", avg_loss, logger=True, sync_dist=True, prog_bar=False)
            logger.info(f"test_loss/{self.current_epoch} epoch: {avg_loss}")
