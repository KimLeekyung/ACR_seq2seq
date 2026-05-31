import torch
import os
import random
import numpy as np
import shutil
import datetime
from glob import glob
from tqdm import tqdm
from base import logger
from torch.utils.data import Dataset
from multiprocessing import Pool
from base.utils import reserve_data, eval_


class BaseAudioDataset(Dataset):
    def __init__(
        self,
        config,
        mode,
        audio_processor,
        username,
        hostname,
        seed,
        **kwargs,
    ):
        """
        Args:
            config (object): hparams configuration
            mode (str): dataset mode can be "train", "eval", "test".
            audio_processor (object): audio processor.
            username (str): username is needed to get information from configuration
            hostname (str): hostname is needed to get information from configuration
            seed (int): seed to fix data random split
        """
        super(BaseAudioDataset, self).__init__()
        self.seed = seed
        self.num_workers = config.data_io["dataset"]["num_workers"]
        self.config = config
        self.data_dir = config.data_io["path"][username][hostname]["data"]
        self.pt_dir = config.data_io["path"][username][hostname]["pt"]
        self.asset_dir = config.data_io["path"][username][hostname]["asset"]
        self.dataset_list = config.data_io["dataset"]["dataset_list"]
        self.only_training = config.data_io["dataset"]["only_training"]
        self.label_type = config.data_io["dataset"]["label_type"]
        self.data_ratio = config.data_io["dataset"]["data_ratio"]
        self.sr = config.data_io["preprocess"][self.label_type]["sr"]
        self.inst_length = eval_(config.data_io["preprocess"][self.label_type]["inst_length"])
        self.skip_interval = eval_(config.data_io["preprocess"][self.label_type]["skip_interval"])
        self.crop_length = eval_(config.data_io["preprocess"][self.label_type]["crop_length"])
        self.hop_length = eval_(config.data_io["preprocess"][self.label_type]["hop_length"])
        self.mode = mode
        self.audio_processor = audio_processor

        # data preprocessing directory name
        self._set_data_dir_name()

        # augmentation factors
        self._set_aug_factors()

        self._run_preprocessing("audio")
        self._run_preprocessing("label")

        # pt file paths
        self.pt_paths = self._get_pt_paths()
        logger.info("%d data loaded for %s dataset" % (len(self.pt_paths), self.mode))
    

    def _set_data_dir_name(self):
        """
        Declare label string first in sub class
        """
        # data preprocessing directory name
        self.audio_string = "%d_%d_%d" % (self.sr, self.inst_length, self.skip_interval)
        self.label_string = "%s_%d_%d_%d_%d" % (
            self.label_type,
            self.sr,
            self.inst_length,
            self.skip_interval,
            self.hop_length,
        )

    def _set_aug_factors(self):
        """
        Get the pitch augmentation factors. If there is no default, pitch is set to 0.
        """
        self.aug = self.config.data_io["preprocess"][self.label_type].get("aug")
        # set default aug list
        if self.aug is None:
            self.aug = {"pitch": [0]}
        else:
            self.aug["pitch"] = self.aug.get("pitch") if self.aug.get("pitch") is not None else [0]

    def _get_audio_paths(self, dataset):
        """
        Args:
            dataset (str): dataset name

        Returns:
            audio_paths (list): Audio paths with format of wav and mp3
        """
        audio_paths = (
            glob(os.path.join(self.data_dir, "audio", dataset, "*.mp3"))
            + glob(os.path.join(self.data_dir, "audio", dataset, "*.wav"))
        )
        return audio_paths

    def _audio_preprocessing(self, audio_path, mono=True):
        """
        1. load audio => (2. apply augmentation) => 3. slice and save

        waveform (torch.FloatTensor): (C, T) where C = number of channels (1 for mono), T = number of samples

        Args:
            audio_path (path): audio file path
            mono (bool, optional): load audio file to mono channel . Defaults to True.
        """
        save_dir = os.path.join(
            self.pt_dir,
            "audio",
            self.audio_string,
            os.path.split(os.path.dirname(audio_path))[-1],
            os.path.splitext(os.path.basename(audio_path))[0].replace(".vocal", ""),
        )
        save_dir_exist = os.path.exists(save_dir)
        os.makedirs(save_dir, exist_ok=True)

        # mark start of preprocessing
        reserved, reserved_path = reserve_data(audio_path, save_dir)

        try:
            waveform, _ = self.audio_processor.load(
                audio_path, sr=self.sr, mono=mono
            )
        except Exception as e:
            logger.info(f"error occured when loading wave from {audio_path}")
            logger.info(f"error message: {str(e)}")
            os.remove(reserved_path)
            return

        # save through windowing
        # augmentation in __getitem__
        pitch_factor = 0
        idx = 0
        while (idx * self.skip_interval + self.inst_length) <= waveform.shape[-1]:
            position = idx * self.skip_interval
            result = dict()

            # slice with labels
            # remove graph to reduce disk memory consumption (tensor => numpy => tensor)
            result["wave"] = torch.FloatTensor(waveform[:, position : position + self.inst_length].numpy())

            # save
            if result["wave"].shape[-1] == self.inst_length:
                torch.save(result, os.path.join(save_dir, f"%d_p{pitch_factor}.pt" % idx))

            idx += 1

        # preprocessing done, so delete the mark
        os.remove(reserved_path)

    def _get_label_paths(self, dataset):
        """
        Args:
            dataset (str): dataset name

        Returns:
            paths (list of list): list of labels list. The first element of the list is the label path.
        """
        label_paths = glob(os.path.join(self.data_dir, "label", self.label_type, dataset, "*.lab"))
        paths = list()
        for label_path in label_paths:
            paths.append([label_path])
        return paths

    def _get_audio_pt_max_index(self, label_path_list):
        """
        Get the max index among the audio preprocessed files
        Args:
            label_path_list (list of paths): label file paths
        Returns:
            max_index (int): the max index among the audio preprocessed files
        """
        audio_pt_dir = os.path.join(
            self.pt_dir,
            "audio",
            self.audio_string,
            os.path.split(os.path.dirname(label_path_list[0]))[-1],
            os.path.splitext(os.path.basename(label_path_list[0]))[0].replace(".vocal", "").replace(".beat", ""),
        )
        audio_pt_list = glob(os.path.join(audio_pt_dir, "*.pt"))
        max_index = max([int(os.path.basename(i).split("_")[0]) for i in audio_pt_list] + [-1])
        return max_index

    def load_labels(self, label_path_list):
        """Load all relevant label files
        Args:
            label_path_list (list of paths): label file paths.

        Returns:
            label_dict (dict): labels dictionary
        """
        label_dict = dict()
        return label_dict

    def label_augmentation(self, label_dict, pitch_factor):
        """Change the label to suit the augmentation factor

        Args:
            label_dict (dict): labels dictionary
            pitch_factor (int or float): pitch augmentation factor. Default value is 0

        Returns:
            aug_label_dict: augmented labels dictionary
        """
        aug_label_dict = label_dict
        return aug_label_dict

    def _label_indexing(self, label_dict, idx, label_path_list):
        """
        Args:
            label_dict (dict): labels dictionary
            idx (int): index in sliding window
            label_path_list (list of paths): label file paths.

        Returns:
            result: sliced labels dict
        """
        start_position = idx * self.skip_interval
        end_position = start_position + self.inst_length
        result = dict()

        start = start_position / self.sr // self.hop_length
        end = end_position / self.sr // self.hop_length

        # remove graph to reduce disk memory consumption
        for k, v in label_dict.items():
            if torch.is_tensor(v):
                dtype = v.dtype
                result[k] = torch.tensor(v[start:end].numpy(), dtype=dtype)

        return result

    def _label_preprocessing(self, label_path_list):
        """
        1. load label files => 2. get max index => (3. apply augmentation) => 4. slice and save

        Args:
            label_path_list (list of paths): label file paths
        """
        save_dir = os.path.join(
            self.pt_dir,
            "label",
            self.label_string,
            os.path.split(os.path.dirname(label_path_list[0]))[-1],
            os.path.splitext(os.path.basename(label_path_list[0]))[0],
        )
        save_dir_exist = os.path.exists(save_dir)
        os.makedirs(save_dir, exist_ok=True)

        # mark start of preprocessing
        reserved, reserved_path = reserve_data(label_path_list[0], save_dir)

        label_dict = self.load_labels(label_path_list)
        max_index = self._get_audio_pt_max_index(label_path_list)

        # save through windowing
        # augmentation in __getitem__
        pitch_factor = 0
        for idx in range(max_index + 1):
            result = self._label_indexing(label_dict.copy(), idx, label_path_list)

            if result is not None:
                # save
                torch.save(result, os.path.join(save_dir, f"%d_p{pitch_factor}.pt" % idx))

        # preprocessing done, so delete the mark
        os.remove(reserved_path)

    def _run_preprocessing(self, processing_mode):
        """
        Args:
            processing_mode (str): processing_mode can be audio or label
        """

        # select preprocessing mode
        if processing_mode == "audio":
            data_string = self.audio_string
            preprocessing = self._audio_preprocessing
            get_paths = self._get_audio_paths
        elif processing_mode == "label":
            data_string = self.label_string
            preprocessing = self._label_preprocessing
            get_paths = self._get_label_paths

        non_existent_list = list()
        for name in self.dataset_list:
            # Check if pre-processing is done
            preprocessing_dir = os.path.join(self.pt_dir, processing_mode, data_string, name)
            is_preprocessed = True if os.path.exists(preprocessing_dir) else False

            if (not is_preprocessed) or (option is not None):
                file_paths = get_paths(name)

                if len(file_paths) == 0:
                    logger.info(f"{name} dataset for {processing_mode} preprocessing doesn't exist")
                    non_existent_list.append(name)
                else:
                    # Preprocess only when dataset mode is train
                    if self.mode == "train":
                        # Delete the original preprocessing data asynchronously

                        if self.num_workers > 1:
                            # Start multi processing
                            with Pool(processes=self.num_workers) as p:
                                list(tqdm(p.imap(preprocessing, file_paths), total=len(file_paths)))
                        else:
                            for file_path in tqdm(file_paths):
                                preprocessing(file_path)

        # Remove non exist dataset
        for i in non_existent_list:
            self.dataset_list.remove(i)

    def _data_split(self):
        """
        The list of pre-processed songs in the label type is classified and saved into train, eval, and test data according to the data ratio.
        """
        self.data_split_dir = os.path.join(
            self.pt_dir,
            "label",
            self.label_string,
            "data_split",
            f"{self.data_ratio['train']}_{self.data_ratio['eval']}_{self.data_ratio['test']}_seed{self.seed}",
        )

        for name in self.dataset_list:
            # load total song names
            titles = np.array(sorted(os.listdir(os.path.join(self.pt_dir, "label", self.label_string, name))))

            # check incomplete data split
            if os.path.exists(os.path.join(self.data_split_dir, name)) and self.seed not in [777, 999]:
                # load title list in total.txt
                total_path = os.path.join(self.data_split_dir, name, "total.txt")
                with open(total_path, "r") as f:
                    dir_list = [n.replace("\n", "") for n in f.readlines()]
                if len(dir_list) != len(titles):
                    shutil.rmtree(os.path.join(self.data_split_dir, name))

            if not os.path.exists(os.path.join(self.data_split_dir, name)):
                os.makedirs(os.path.join(self.data_split_dir, name))

                # save total
                with open(os.path.join(self.data_split_dir, name, "total.txt"), "w") as f:
                    f.write("\n".join(titles.tolist()))

                # fix random seed
                random.seed(self.seed)

                # save data split
                total = sum(self.data_ratio.values())
                for s in self.data_ratio.keys():
                    indices = random.sample(range(len(titles)), round(len(titles) * self.data_ratio[s] / total))
                    with open(os.path.join(self.data_split_dir, name, s + ".txt"), "w") as f:
                        f.write("\n".join(sorted(titles[indices].tolist())))
                    titles = np.delete(titles, indices)
                    total -= self.data_ratio[s]

    def _get_files_for_title(self, dataset_name, title):
        """
        Collect a list of pre-processed audio and label files for song title. Only files that are not augmented are selected at this time.

        Returns:
            paths: a list of pre-processed audio and label files
        """
        paths = list()
        audio_dir = os.path.join(self.pt_dir, 'audio', self.audio_string, dataset_name, title)
        label_dir = os.path.join(self.pt_dir, 'label', self.label_string, dataset_name, title)

        # load only not augmented files
        label_pt_paths = glob(os.path.join(label_dir, "*_p0.pt"))
        for label_pt_path in label_pt_paths:
            # get audio and label paths
            audio_pt_path = os.path.join(audio_dir, os.path.basename(label_pt_path))
            if all([os.path.exists(p) for p in [audio_pt_path]]):
                paths.append([audio_pt_path, label_pt_path])
        return paths

    # Get pt file paths
    def _get_pt_paths(self):
        """
        Collect a list of pre-processed audio and label files for every dataset.
        At this time, the data split and mode are considered.

        Returns:
            paths: a list of pre-processed audio and label files
        """
        self._data_split()

        paths = list()
        for dataset_name in self.dataset_list:
            # skip only trainig dataset
            if self.mode != "train" and dataset_name in self.only_training:
                continue

            # load title list
            if dataset_name in self.only_training:
                list_path = os.path.join(self.data_split_dir, dataset_name, "total.txt")
            else:
                list_path = os.path.join(self.data_split_dir, dataset_name, self.mode + ".txt")

            with open(list_path, "r") as f:
                dir_list = [n.replace("\n", "") for n in f.readlines()]

            # get pt file list
            for title in dir_list:
                paths.extend(self._get_files_for_title(dataset_name, title))
        return paths

    def __len__(self):
        """
        Returns:
            Total number of data instances
        """
        return len(self.pt_paths)

    def _random_crop(self, data):
        """
        Randomly crop audio and label during training

        Args:
            data (dict): audio waveform and labels

        Returns:
            data (dict): random cropped audio and labels
        """
        max_start = len(data["wave"]) - self.crop_length
        start = random.randrange(0, max_start + 1)
        data["wave"] = data["wave"][:, start : start + self.crop_length].unsqueeze(0)
        return data

    def _folding(self, data):
        """
        Random crop is not used for validation and test, but the whole is folded and used

        Args:
            data (dict): audio waveform and labels

        Returns:
            data (dict): folded audio and labels
        """
        num_crop = self.inst_length // self.crop_length
        # reshape with num_crop
        data["wave"] = data["wave"].reshape(num_crop, -1)
        return data

    def _load_pt_files(self, idx):
        """
        1. Loads preprocessed audio and label files
        2. random augmentation for train

        Args:
            idx (int): data index in self.pt_paths
        """
        audio_pt_path, label_pt_path = self.pt_paths[idx]
        audio_dict = torch.load(audio_pt_path)
        label_dict = torch.load(label_pt_path)

        # random augmentation
        if self.mode == "train":
            while True:
                pitch_factor = random.choice(self.aug["pitch"])
                aug_label_dict = self.label_augmentation(label_dict.copy(), pitch_factor)
                if aug_label_dict is not None:
                    label_dict = aug_label_dict
                    audio_dict["wave"] = self.audio_processor.pitch_shift(audio_dict["wave"], pitch_factor)
                    break

        data = dict()
        data.update(audio_dict)
        data.update(label_dict)
        return data

    def __getitem__(self, idx):
        """
        1. Loads preprocessed audio and label files
        2. return with proper handling

        Args:
            idx (int): data index in self.pt_paths
        """

        data = self._load_pt_files(idx)

        # random crop only for train, folding instance for eval, test
        if self.mode == "train":
            return self._random_crop(data)
        else:
            return self._folding(data)

    def collate_fn(self, batch):
        raise NotImplementedError("Implement label specific collate function.")
