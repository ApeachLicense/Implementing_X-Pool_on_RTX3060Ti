import os
import cv2
import sys
import torch
import random
import itertools
import numpy as np
import pandas as pd
import ujson as json
from PIL import Image
from torchvision import transforms
from collections import defaultdict
from modules.basic_utils import load_json
from torch.utils.data import Dataset
from config.base_config import CAPTION_TEACHER_LOSSES, Config
from datasets.video_capture import VideoCapture
from datasets import fourth_pilot
from modules.soft_target import CaptionBank


class MSRVTTDataset(Dataset):
    """
        videos_dir: directory where all videos are stored 
        config: AllConfig object
        split_type: 'train'/'test'
        img_transforms: Composition of transforms
    """
    def __init__(self, config: Config, split_type = 'train', img_transforms=None):
        self.config = config
        self.videos_dir = config.videos_dir
        self.img_transforms = img_transforms
        self.split_type = split_type
        db_file = 'data/MSRVTT/MSRVTT_data.json'
        test_csv = 'data/MSRVTT/MSRVTT_JSFUSION_test.csv'
        pilot = config.msrvtt_train_file in (fourth_pilot.RANDOM, fourth_pilot.PAIRED)
        if pilot:
            test_csv = fourth_pilot.SPLIT_DIR / 'validation.csv'

        if config.msrvtt_train_file == '7k':
            train_csv = 'data/MSRVTT/MSRVTT_train.7k.csv'
        else:
            train_csv = 'data/MSRVTT/MSRVTT_train.9k.csv'

        self.db = load_json(db_file)
        if split_type == 'train':
            if pilot:
                self.train_vids = (fourth_pilot.SPLIT_DIR / 'train_video_ids.txt').read_text().splitlines()
            else:
                train_df = pd.read_csv(train_csv)
                self.train_vids = train_df['video_id'].unique()
            self._compute_vid2caption()
            self._construct_all_train_pairs()
            self.caption_bank = self._load_caption_bank(config)
        else:
            self.test_df = pd.read_csv(test_csv)

            
    def __getitem__(self, index):
        video_path, caption, video_id = self._get_vidpath_and_caption_by_index(index)
        imgs, idxs = VideoCapture.load_frames_from_video(video_path, 
                                                         self.config.num_frames, 
                                                         self.config.video_sample_type)

        # process images of video
        if self.img_transforms is not None:
            imgs = self.img_transforms(imgs)

        item = {
            'video_id': video_id,
            'video': imgs,
            'text': caption,
        }
        if self.split_type == 'train' and self.caption_bank is not None:
            item.update(self.caption_bank.fields(video_id, caption))
        return item

    def _load_caption_bank(self, config):
        """Load the frozen caption features only for caption-teacher losses."""
        path = getattr(config, 'soft_target_features', None)
        if getattr(config, 'loss', 'clip') not in CAPTION_TEACHER_LOSSES or not path:
            return None
        bank = CaptionBank.load(path)
        bank.check_split(self.vid2caption, self.train_vids)
        return bank

    
    def __len__(self):
        if self.split_type == 'train':
            return len(self.all_train_pairs)
        return len(self.test_df)


    def _get_vidpath_and_caption_by_index(self, index):
        # returns video path and caption as string
        if self.split_type == 'train':
            vid, caption = self.all_train_pairs[index]
            video_path = os.path.join(self.videos_dir, vid + '.mp4')
        else:
            vid = self.test_df.iloc[index].video_id
            video_path = os.path.join(self.videos_dir, vid + '.mp4')
            caption = self.test_df.iloc[index].sentence

        return video_path, caption, vid

    
    def _construct_all_train_pairs(self):
        self.all_train_pairs = []
        if self.split_type == 'train':
            for vid in self.train_vids:
                for caption in self.vid2caption[vid]:
                    self.all_train_pairs.append([vid, caption])

            
    def _compute_vid2caption(self):
        self.vid2caption = defaultdict(list)
        for annotation in self.db['sentences']:
            caption = annotation['caption']
            vid = annotation['video_id']
            self.vid2caption[vid].append(caption)
