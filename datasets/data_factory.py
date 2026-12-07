from config.base_config import Config
from datasets.model_transforms import init_transform_dict
from datasets.msrvtt_dataset import MSRVTTDataset
from datasets.msvd_dataset import MSVDDataset
from datasets.lsmdc_dataset import LSMDCDataset
from torch.utils.data import DataLoader
import torch
from datasets.resumable import ResumableBatchSampler, SeededDataset
from datasets import fourth_pilot

class DataFactory:

    @staticmethod
    def get_data_loader(config: Config, split_type='train'):
        img_transforms = init_transform_dict(config.input_res)
        train_img_tfms = img_transforms['clip_train']
        test_img_tfms = img_transforms['clip_test']

        if config.dataset_name == "MSRVTT":
            if split_type == 'train':
                dataset = MSRVTTDataset(config, split_type, train_img_tfms)
                if config.msrvtt_train_file in (fourth_pilot.RANDOM, fourth_pilot.PAIRED):
                    supported_batches = (32, 48, 64) if config.msrvtt_train_file == fourth_pilot.RANDOM else (32,)
                    if (config.num_epochs, config.seed) != (1, fourth_pilot.SEED) or config.batch_size not in supported_batches:
                        raise ValueError('The internal pilot requires one pass, seed 24 and a supported batch size')
                    full_rows = dataset.all_train_pairs
                    order = fourth_pilot.pilot_order(full_rows, config.msrvtt_train_file)
                    # Canonical indices keep each pair's augmentation seed identical in A/B/C.
                    selected = sorted(order)
                    local = {original: i for i, original in enumerate(selected)}
                    dataset.all_train_pairs = [full_rows[i] for i in selected]
                    loader = DataFactory.training_loader(dataset, config)
                    loader.batch_sampler.order = torch.tensor([local[i] for i in order])
                    return loader
                return DataFactory.training_loader(dataset, config)
            else:
                dataset = MSRVTTDataset(config, split_type, test_img_tfms)
                return DataLoader(dataset, batch_size=getattr(config, 'eval_batch_size', config.batch_size),
                           shuffle=False, num_workers=config.num_workers)

        elif config.dataset_name == "MSVD":
            if split_type == 'train':
                dataset = MSVDDataset(config, split_type, train_img_tfms)
                return DataFactory.training_loader(dataset, config)
            else:
                dataset = MSVDDataset(config, split_type, test_img_tfms)
                return DataLoader(dataset, batch_size=getattr(config, 'eval_batch_size', config.batch_size),
                        shuffle=False, num_workers=config.num_workers)
            
        elif config.dataset_name == 'LSMDC':
            if split_type == 'train':
                dataset = LSMDCDataset(config, split_type, train_img_tfms)
                return DataFactory.training_loader(dataset, config)
            else:
                dataset = LSMDCDataset(config, split_type, test_img_tfms)
                return DataLoader(dataset, batch_size=getattr(config, 'eval_batch_size', config.batch_size),
                            shuffle=False, num_workers=config.num_workers)

        else:
            raise NotImplementedError

    @staticmethod
    def training_loader(dataset, config):
        sampler = ResumableBatchSampler(len(dataset), config.batch_size, config.seed)
        return DataLoader(
            SeededDataset(dataset, sampler.seed), batch_sampler=sampler,
            num_workers=config.num_workers,
            # Iterator creation on resume must not consume the model's CPU RNG.
            generator=torch.Generator().manual_seed(sampler.seed),
        )
