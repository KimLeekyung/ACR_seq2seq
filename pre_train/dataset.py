import torch
import os
import mir_eval
import random
import numpy as np
import shutil
from glob import glob
from collections import defaultdict

from base.dataset import BaseAudioDataset
from base.utils import reserve_data

NOTE_CLASS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"] + ["N"]
NOTE_DICT = {NOTE_CLASS[i]: i for i in range(len(NOTE_CLASS))}
QUALITY_CLASS = ["maj", "min", "dim", "aug", "maj7", "min7", "7", "dim7", "hdim7", "minmaj7", "maj6", "min6", "sus2", "sus4"] + ["<quality>N"]

LARGE_VOCAB_CLASS = [f'{i}:{j}' for i in NOTE_CLASS[:-1] for j in QUALITY_CLASS[:-1]] + ["X", "N"]
LARGE_VOCAB_DICT = {LARGE_VOCAB_CLASS[i]: i for i in range(len(LARGE_VOCAB_CLASS))}
assert len(LARGE_VOCAB_CLASS) == len(LARGE_VOCAB_DICT), "No duplicates"


class TEDataset(BaseAudioDataset):
    def __init__(self, config, mode, audio_processor, username, hostname, seed, fold, **kwargs):
        self.fold = fold
        super().__init__(config, mode, audio_processor, username, hostname, seed, **kwargs)

    def _get_label_paths(self, dataset):
        data_paths = list()
        audio_dir = os.path.join(self.data_dir, "audio", dataset)
        chord_dir = os.path.join(self.data_dir, "label", dataset)

        for i in glob(os.path.join(audio_dir, "*.mp3")):
            chord_path = os.path.join(chord_dir, os.path.basename(i)).replace(".mp3", ".lab")

            if os.path.exists(chord_path):
                data_paths.append([chord_path])

        return data_paths

    def load_labels(self, label_path_list):
        label_dict = dict()

        # chord
        if os.path.exists(label_path_list[0]):
            intervals, labels = mir_eval.io.load_labeled_intervals(label_path_list[0])
            chord_sequence = defaultdict(list)
            for (start, end), label in zip(intervals, labels):
                if label != "N":
                    root_num, _, _ = mir_eval.chord.encode(label)        
                    _, quality, _, _ = mir_eval.chord.split(label, reduce_extended_chords=True)
                else:
                    root_num = 12
                    quality = "<quality>N"
                if round(start, 2) != round(end, 2):
                    chord_sequence[round(start, 2)].append([f"{NOTE_CLASS[root_num]}", f"{quality}", "<start>"])
                    chord_sequence[round(end, 2)].append([f"{NOTE_CLASS[root_num]}", f"{quality}", "<end>"])
            label_dict["chord"] = chord_sequence

        return label_dict

    def _label_indexing(self, label_dict, idx, label_path_list):
        assert self.inst_length % self.hop_length == 0, "inst length should be multiples of hop length"
        position = idx * self.skip_interval
        result = dict()

        for k, v in label_dict.items():
            result[k] = dict()

            # add initial event
            previous_list = np.where(np.array(list(label_dict[k].keys())) <= (position / self.sr))[0].tolist()
            if previous_list:
                init_event_time = list(label_dict[k].keys())[previous_list[-1]]
                result[k][round(init_event_time - (position / self.sr), 2)] = label_dict[k][init_event_time]

            # add events in the instance
            for t, vv in v.items():
                if t > (position / self.sr) and t <= (position + self.inst_length) / self.sr:
                    result[k][round(t - (position / self.sr), 2)] = vv

        return result

    def _label_preprocessing(self, label_path_list):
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

        # load_label exception and remove directories
        if label_dict is None:
            shutil.rmtree(save_dir)
            return

        max_index = self._get_audio_pt_max_index(label_path_list)

        # augmentation will be applied in __getitem__
        pitch_factor = 0
        for idx in range(max_index + 1):
            result = self._label_indexing(label_dict.copy(), idx, label_path_list)

            if result is not None:
                torch.save(result, os.path.join(save_dir, f"%d_p{pitch_factor}.pt" % idx))

        # preprocessing done, so delete the mark
        os.remove(reserved_path)

    def _get_files_for_title(self, dataset_name, title):
        paths = list()
        audio_dir = os.path.join(self.pt_dir, "audio", self.audio_string, dataset_name, title)
        label_dir = os.path.join(self.pt_dir, "label", self.label_string, dataset_name, title)

        # load only not augmented files
        label_pt_paths = glob(os.path.join(label_dir, "*_p0.pt"))
        for label_pt_path in label_pt_paths:
            # get audio and label paths
            audio_pt_path = os.path.join(audio_dir, os.path.basename(label_pt_path))

            if os.path.exists(audio_pt_path):
                paths.append([audio_pt_path, label_pt_path])
        return paths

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
                list_path = os.path.join(self.data_split_dir % self.fold, dataset_name, "total.txt")
            else:
                list_path = os.path.join(self.data_split_dir % self.fold, dataset_name, self.mode + ".txt")

            with open(list_path, "r") as f:
                dir_list = [n.replace("\n", "") for n in f.readlines()]

            # get pt file list
            for title in dir_list:
                paths.extend(self._get_files_for_title(dataset_name, title))
        return paths

    def _data_split(self):
        if self.fold not in [0, 1, 2, 3, 4]:
            raise NotImplementedError()

        self.data_split_dir = os.path.join(
            self.pt_dir,
            "label",
            self.label_string,
            "data_split",
            "5-fold_%d",
        )

        for name in self.dataset_list:
            # load total song names
            titles = sorted(os.listdir(os.path.join(self.pt_dir, "label", self.label_string, name)))

            # check incomplete data split
            if os.path.exists(os.path.join(self.data_split_dir % self.fold, name)):
                # load title list in total.txt
                total_path = os.path.join(self.data_split_dir % self.fold, name, "total.txt")
                with open(total_path, "r") as f:
                    dir_list = [n.replace("\n", "") for n in f.readlines()]
                if len(dir_list) != len(titles):
                    shutil.rmtree(os.path.join(self.data_split_dir % self.fold, name))

            if not os.path.exists(os.path.join(self.data_split_dir % self.fold, name)):
                quotient = len(titles) // 5
                remainder = len(titles) % 5
                fold_num = [0] + [quotient] * 5
                for i in range(remainder):
                    fold_num[i + 1] += 1
                for i in range(5):
                    fold_num[i + 1] += fold_num[i]

                for num in range(5):
                    os.makedirs(os.path.join(self.data_split_dir % num, name))
                    # save total
                    with open(os.path.join(self.data_split_dir % num, name, "total.txt"), "w") as f:
                        f.write("\n".join(titles))
                    # split
                    train, valid = list(), list()
                    for k in range(5):
                        if k == num:
                            valid += titles[fold_num[k] : fold_num[k + 1]]
                        else:
                            train += titles[fold_num[k] : fold_num[k + 1]]

                    with open(os.path.join(self.data_split_dir % num, name, "train.txt"), "w") as f:
                        f.write("\n".join(train))
                    with open(os.path.join(self.data_split_dir % num, name, "eval.txt"), "w") as f:
                        f.write("\n".join(valid))
                    with open(os.path.join(self.data_split_dir % num, name, "test.txt"), "w") as f:
                        f.write("")

    def label_augmentation(self, label_dict, pitch_factor):
        if pitch_factor == 0:
            return label_dict

        aug_label_dict = dict()

        if "chord" in label_dict:
            value_dict = defaultdict(list)
            for k, v in label_dict["chord"].items():
                for root, quality, state in v:
                    if root != "N":
                        root_num = NOTE_DICT[root]
                        root_num = (root_num + pitch_factor) % 12
                        root = NOTE_CLASS[root_num]
                    value_dict[k].append([root, quality, state])
            aug_label_dict["chord"] = value_dict

        assert len(aug_label_dict.keys()) == len(label_dict.keys()), "augmentation should be applied to every elements"
        return aug_label_dict

    def _load_pt_files(self, idx):
        audio_pt_path, label_pt_path = self.pt_paths[idx]

        data = dict()
        data.update(torch.load(audio_pt_path))
        label_dict = torch.load(label_pt_path)

        # random augmentation
        if self.mode == "train":
            while True:
                pitch_factor = random.choice(self.aug["pitch"])
                aug_label_dict = self.label_augmentation(label_dict, 1.0, pitch_factor)
                if aug_label_dict is not None:
                    data["wave"] = self.audio_processor.pitch_shift(data["wave"], pitch_factor)
                    label_dict = aug_label_dict
                    break

        data.update(label_dict)
        return data

    def _random_crop(self, data):
        seq_len = self.crop_length // self.hop_length + 1
        max_start = (self.inst_length // self.hop_length + 1) - seq_len
        start = random.randrange(0, max_start + 1)
        data["wave"] = data["wave"][:, start * self.hop_length : (start * self.hop_length + self.crop_length)]

        start_time = (start * self.hop_length) / self.sr
        end_time = (start * self.hop_length + self.crop_length) / self.sr

        chords = np.array([LARGE_VOCAB_DICT["N"]] * (seq_len - 1))
        fps = self.sr // self.hop_length
        
        start = 0
        for k, v in data["chord"].items():
            if k >= start_time and k <= end_time:
                for event in v:
                    root, quality, token = event
                    if token == "<start>":
                        start = round((k - start_time) * fps)
                    elif token == "<end>":
                        end = round((k - start_time) * fps)
                        if root != "N" and quality != "<quality>N":
                            chords[start:end+1] = LARGE_VOCAB_DICT[f"{root}:{quality}"]
                        start = end
                    else:
                        raise NotImplementedError 
        data["chord"] = chords.reshape(1, -1)
        return data

    def _folding(self, data):
        num_crop = self.inst_length // self.crop_length
        data["wave"] = data["wave"].reshape(num_crop, -1)

        inst_len = self.inst_length // self.hop_length
        chords = np.array([LARGE_VOCAB_DICT["N"]] * inst_len)
        fps = self.sr // self.hop_length
        
        start = 0
        for k, v in data["chord"].items():
            if k >= 0 and k <= inst_len:
                for event in v:
                    root, quality, token = event
                    if token == "<start>":
                        start = round(k * fps)
                    elif token == "<end>":
                        end = round(k * fps)
                        if root != "N" and quality != "<quality>N":
                            chords[start:end+1] = LARGE_VOCAB_DICT[f"{root}:{quality}"]
                        start = end
                    else:
                        raise NotImplementedError

        data["chord"] = chords.reshape(num_crop, -1)
        return data

    def collate_fn(self, batch):
        result = dict()
        result["waveform"] = torch.cat([i.pop("wave") for i in batch])
        result["chord"] = np.concatenate([i["chord"] for i in batch])
        return result
