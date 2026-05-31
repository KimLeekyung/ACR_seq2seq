import torch
import pytorch_lightning as pl
from typing import Dict, Any, Optional
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from base.dataset import BaseAudioDataset
from base import logger


class BaseDataModule(pl.LightningDataModule):
    def __init__(self, config: Dict[str, Any], hvd=None, dataset: Dataset=None, **kwargs):
        super().__init__()
        self.dataset = BaseAudioDataset if dataset is None else dataset
        self.config = config
        self.dataloader_config = config.data_io["loader"]
        self.kwargs = kwargs
        self.hvd = hvd

        self.sampler_args = dict()

        self.setup()

    def setup(self, stage: Optional[str] = None):
        self.train_dataset = self.get_dataset("train")
        self.val_dataset = self.get_dataset("eval")
        self.test_dataset = self.get_dataset("test")

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        sampler = DistributedSampler(self.train_dataset, drop_last=True, shuffle=True, **self.sampler_args)
        return DataLoader(
            dataset=self.train_dataset, collate_fn=self.train_dataset.collate_fn, **self.dataloader_config, sampler=sampler,
        )

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        dataset = self.val_dataset
        kwargs = self.dataloader_config
        kwargs["batch_size"] = max(kwargs["batch_size"] // (dataset.inst_length // dataset.crop_length), 1)
        if self.hvd is None:
            kwargs["shuffle"] = False
            kwargs["drop_last"] = False
        else:
            sampler = DistributedSampler(dataset, drop_last=False, shuffle=False, **self.sampler_args)
            kwargs["sampler"] = sampler
        return DataLoader(dataset=dataset, collate_fn=dataset.collate_fn, **kwargs)

    def test_dataloader(self) -> torch.utils.data.DataLoader:
        dataset = self.test_dataset
        kwargs = self.dataloader_config
        kwargs["batch_size"] = max(kwargs["batch_size"] // (dataset.inst_length // dataset.crop_length), 1)
        if self.hvd is None:
            kwargs["shuffle"] = False
            kwargs["drop_last"] = False
        else:
            sampler = DistributedSampler(dataset, drop_last=False, shuffle=False, **self.sampler_args)
            kwargs["sampler"] = sampler
        return DataLoader(dataset=dataset, collate_fn=dataset.collate_fn, **kwargs)

    def get_dataset(self, mode: str, **kwargs) -> torch.utils.data.Dataset:
        dataset = self.dataset(self.config, mode, **self.kwargs)
        return dataset
