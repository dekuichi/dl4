import torch
import torchvision
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
to_tensor = T.ToTensor()
import typing as tp
import os

class CLIPDataset(Dataset):
    def __init__(self, image_filenames, captions, tokenizer, image_path=""):
        """
        :image_path -- path to images
        image_filenames and cpations must have the same length; so, if there are
        multiple captions for each image, the image_filenames must have repetitive
        file names
        :tokenizer -- LM Tokenizer 
        """
        self.max_tokenizer_length = 200
        self.truncation = True
        self.padding = True
        self.image_path = image_path
        self.image_filenames = image_filenames
        self.captions = list(captions)
        self.tokenizer = tokenizer
        self.encoded_captions = self.tokenizer(
            self.captions,
            padding=True,
            truncation=self.truncation,
            max_length=self.max_tokenizer_length
        )
        self.transforms = T.Resize((224, 224))

    def __getitem__(self, idx: int) -> tp.Dict[str, tp.Union[torch.Tensor, str]]:

        """
        This one should return dict(keys=['image', 'caption'], value=[Image, Caption])
        """
        item = {
            key: torch.tensor(values[idx]) for key, values in self.encoded_captions.items()
        }
        image_path = self.image_filenames[idx]
        if self.image_path and not os.path.isabs(image_path):
            image_path = os.path.join(self.image_path, image_path)
        image = Image.open(image_path).convert("RGB")
        image = self.transforms(image)
        item['image'] = to_tensor(image).permute(1, 2, 0)
        item['caption'] = self.captions[idx]
        return item


    def __len__(self):
        return len(self.captions)
