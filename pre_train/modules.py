import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any

from base.modules import BaseModule
from base.utils import logger
from pre_train.model import *

class TEModule(BaseModule):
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
        self.model_name = self.metric_config["model_name"]
        return eval(self.model_name)(**self.model_config)

    def configure_metrics(self):
        metrics = dict()
        for k in ["acc"]:
            metrics[f"train_{k}"] = torch.tensor([])
            metrics[f"val_{k}"] = torch.tensor([])
            metrics[f"test_{k}"] = torch.tensor([])
        return metrics

    def configure_criterions(self):
        return nn.CrossEntropyLoss()
    
    def forward(self, spec):
        output = self.model(spec)
        return output["logits"]

    def step(self, batch, stage):
        spectrogram = self.signal_processor(batch.pop("waveform")).permute(0, 2, 1)
        labels = torch.from_numpy(batch["chord"]).to(spectrogram.device)
        results = self.forward(spectrogram)
        loss = self.criterion(results.permute(0, 2, 1), labels)
        
        _, prediction = torch.max(results, dim=-1)
        acc = (prediction == labels).type_as(spectrogram).mean()
        self.metrics[f"{stage}_acc"] = torch.cat((self.metrics[f"{stage}_acc"], torch.tensor([acc])))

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
            metric = self.metrics[k].mean()
            self.log(k, metric, logger=True, sync_dist=True, prog_bar=False)
            logger.info(f"{k}/{self.current_epoch} epoch: {metric}")
            self.metrics[k] = torch.tensor([])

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
            metric = self.metrics[k].mean()
            self.log(k, metric, logger=True, sync_dist=True, prog_bar=False)
            logger.info(f"{k}/{self.current_epoch} epoch: {metric}")
            self.metrics[k] = torch.tensor([])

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
            metric = self.metrics[k].mean()
            self.log(k, metric, logger=True, sync_dist=True, prog_bar=False)
            logger.info(f"{k}/{self.current_epoch} epoch: {metric}")
            self.metrics[k] = torch.tensor([])

        if self.test_step_outputs:
            avg_loss = np.mean(self.test_step_outputs)
            self.log("test_loss", avg_loss, logger=True, sync_dist=True, prog_bar=False)
            logger.info(f"test_loss/{self.current_epoch} epoch: {avg_loss}")
