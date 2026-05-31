import os
from torch import optim
from functools import reduce
from torch.utils.data import DataLoader
from base import logger
import traceback


def get_loader(config, dataset, mode, audio_processor, **dataset_kwargs):
    dataset = dataset(config, mode, audio_processor, **dataset_kwargs)
    shuffle = True if mode == "train" else False

    kwargs = dict()
    kwargs.update(config.data_io["loader"])
    # reduce batch size for folding
    if mode in ["eval", "test"]:
        kwargs["batch_size"] = max(kwargs["batch_size"] // (dataset.inst_length // dataset.crop_length), 1)

    loader = DataLoader(dataset=dataset, shuffle=shuffle, collate_fn=dataset.collate_fn, **kwargs)
    return loader


def get_optimizer(params, lr, config, name="adam"):
    name = name.lower()
    if name == "adam":
        optimizer = optim.Adam(params, lr=lr, **config[name])
    else:
        raise RuntimeError("%s is not available." % name)
    return optimizer


def get_scheduler(optimizer, config, name="ReduceLROnP", **kwargs):
    name = str(name).lower()
    if name == "none":
        scheduler = None
        return scheduler
    elif name == "reducelronp":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, **config[name])
        scheduler.update_cycle = "epoch"
    else:
        raise RuntimeError("%s scheduler is not available." % name)
    scheduler.name = name

    return scheduler


def make_asset_dir(asset_path, restore_epoch, config):
    if restore_epoch == -1:
        if not os.path.exists(asset_path):
            os.makedirs(asset_path)
        config.save(os.path.join(asset_path, "hparams.yaml"))
        if not os.path.exists(os.path.join(asset_path, "model")):
            os.makedirs(os.path.join(asset_path, "model"))
        logger.add_filehandler(os.path.join(asset_path, "log.txt"))
    else:
        config.save(os.path.join(asset_path, f"hparams_with_restore_{restore_epoch}.yaml"))
        logger.add_filehandler(os.path.join(asset_path, f"log_with_restore_{restore_epoch}.txt"))


def reserve_data(audio_path, save_dir):
    reserved = False
    reserved_path = os.path.join(save_dir, os.path.splitext(os.path.basename(audio_path))[0] + "_reserved.txt")
    if os.path.exists(reserved_path):
        reserved = True
    else:
        try:
            with open(reserved_path, "w") as f:
                f.write("")
        except Exception as e:
            # exception for unexpected error (file name too long)
            with open(os.path.join(save_dir, "error.txt"), "a") as f:
                f.write("%s\n%s\n" % (audio_path, traceback.format_exc()))
            print(f"==== error audio path: {audio_path}")
            print("\n%s" % traceback.format_exc())
            reserved = True
    return reserved, reserved_path


def check_processed(audio_paths, save_dir):
    processed_list = os.listdir(save_dir)
    processed_list = [p[: p.find(".")] for p in processed_list]
    processed_list = [p.replace("_reserved.txt", "") for p in processed_list]
    audio_paths = [a for a in audio_paths if os.path.basename(a)[: os.path.basename(a).find(".")] not in processed_list]

    return audio_paths

def eval_(x):
    """
    Args:
        x (str): string with operations

    Returns:
        (int): Result value to which operations are applied
    """
    return int(eval(str(x)))
