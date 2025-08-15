import os
import argparse
import numpy as np
from tqdm import tqdm
import logging
from glob import glob
from pandas import DataFrame, Series
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import math
from PIL import Image


from utils import setup_seed, cos_sim
from model.adapter import AdaptedCLIP
from model.clip import create_model
from dataset import get_dataset, DOMAINS
from forward_utils import (
    get_adapted_text_embedding,
    calculate_similarity_map,
    metrics_eval,
    visualize,
)
import warnings

warnings.filterwarnings("ignore")

cpu_num = 4

os.environ["OMP_NUM_THREADS"] = str(cpu_num)
os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_num)
os.environ["MKL_NUM_THREADS"] = str(cpu_num)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_num)
os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_num)
torch.set_num_threads(cpu_num)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class FolderDataset(Dataset):
    def __init__(self, root_dir, img_size, augment=False):
        self.samples = []
        self.img_size = img_size
        self.augment = augment

        # Normalization same as original dataset
        self.normalize = transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        )

        # Augmentations (optional, matches BaseDataset style)
        self.transforms_list = [
            transforms.RandomApply(
                [transforms.RandomRotation(degrees=math.degrees(math.pi / 6))], p=0.5
            ),
            transforms.RandomApply(
                [transforms.RandomAffine(degrees=0, translate=(0.15, 0.15))], p=0.5
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
        ]

        # Collect samples
        for label_name in ["normal", "anomaly"]:
            label = 0 if label_name == "normal" else 1
            folder = os.path.join(root_dir, label_name)
            for fname in os.listdir(folder):
                if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append({
                        "path": os.path.join(folder, fname),
                        "label": label,
                        "class_name": label_name  # or a fixed category
                    })

        # Image and mask transforms
        self.transform_x = transforms.Compose([
            transforms.Resize((img_size, img_size), Image.BICUBIC),
            transforms.ToTensor(),
            self.normalize
        ])
        self.transform_mask = transforms.Compose([
            transforms.Resize((img_size, img_size), Image.NEAREST),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = Image.open(sample["path"]).convert("RGB")
        img = self.transform_x(img)

        # Dummy mask for normal/anomaly eval
        if sample["label"] == 1:
            # For anomaly you could load GT mask if you have it; here we just put all-ones
            mask = torch.ones([1, self.img_size, self.img_size])
        else:
            mask = torch.zeros([1, self.img_size, self.img_size])

        if self.augment:
            # Apply same transform logic as BaseDataset
            random_transform = transforms.Compose(self.transforms_list)
            transform_tensor = torch.cat([img, mask], dim=0)
            transform_tensor = random_transform(transform_tensor)
            img = transform_tensor[0:3, :, :]
            mask = transform_tensor[3:4, :, :]

        return {
            "image": img,
            "mask": mask,
            "label": torch.tensor(sample["label"], dtype=torch.int64),
            "file_name": os.path.basename(sample["path"]),
            "class_name": sample["class_name"],
        }


def get_predictions(
    model: nn.Module,
    class_text_embeddings: torch.Tensor,
    test_loader: DataLoader,
    device: str,
    img_size: int,
    dataset: str = "MVTec",
):
    masks = []
    labels = []
    preds = []
    preds_image = []
    file_names = []
    for input_data in test_loader:              # {32, 5}['img'] -> (3, 260, 260)
        image = input_data["image"].to(device)
        mask = input_data["mask"].cpu().numpy()
        label = input_data["label"].cpu().numpy()
        file_name = input_data["file_name"]
        # set up class-specific containers
        class_name = input_data["class_name"]
        assert len(set(class_name)) == 1, "mixed class not supported"
        masks.append(mask)
        labels.append(label)
        file_names.extend(file_name)
        # get text
        epoch_text_feature = class_text_embeddings
        # forward image
        patch_features, det_feature = model(image)
        # calculate similarity and get prediction
        # cls_preds = []
        pred = det_feature @ epoch_text_feature
        pred = (pred[:, 1] + 1) / 2
        preds_image.append(pred.cpu().numpy())
        patch_preds = []
        for f in patch_features:
            # f: bs,patch_num,768
            patch_pred = calculate_similarity_map(
                f, epoch_text_feature, img_size, test=True, domain=DOMAINS[dataset]
            )
            patch_preds.append(patch_pred)
        patch_preds = torch.cat(patch_preds, dim=1).sum(1).cpu().numpy()
        preds.append(patch_preds)
    masks = np.concatenate(masks, axis=0)
    labels = np.concatenate(labels, axis=0)
    preds = np.concatenate(preds, axis=0)
    preds_image = np.concatenate(preds_image, axis=0)
    return masks, labels, preds, preds_image, file_names

def main():
    
    parser = argparse.ArgumentParser(description="Training")
    # model
    parser.add_argument(
        "--model_name",
        type=str,
        default="ViT-L-14-336",
        help="ViT-B-16-plus-240, ViT-L-14-336",
    )
    parser.add_argument("--img_size", type=int, default=518)
    parser.add_argument("--relu", action="store_true")
    # testing
    parser.add_argument("--dataset", type=str, default="MVTec")
    parser.add_argument("--shot", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    # exp
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--save_path", type=str, default="checkpoints/full_shot_run")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--text_norm_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_weight", type=float, default=0.1)
    parser.add_argument("--image_adapt_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_until", type=int, default=3)
    parser.add_argument("--image_adapt_until", type=int, default=6)

    args = parser.parse_args()
    # ========================================================
    setup_seed(args.seed)
    # check save_path and setting logger
    os.makedirs(args.save_path, exist_ok=True)
    logger = logging.getLogger(__name__)
    logging.basicConfig(
        filename=os.path.join(args.save_path, "test.log"),
        encoding="utf-8",
        level=logging.INFO,
    )
    logger.info("args: %s", vars(args))
    # set device
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    # ========================================================
    # load model
    # set up model for testing
    clip_model = create_model(
        model_name=args.model_name,
        img_size=args.img_size,
        device=device,
        pretrained="openai",
        require_pretrained=True,
    )
    clip_model.eval()

    # Testing


    with torch.no_grad():
        text_embeddings = get_adapted_text_embedding(
            clip_model, args.dataset, device
        )

    dataset = FolderDataset(root_dir="test_folder", img_size=518, augment=False)
    image_dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    with torch.no_grad():
        class_text_embeddings = text_embeddings[class_name]
        masks, labels, preds, preds_image, file_names = get_predictions(
            model=model,
            class_text_embeddings=class_text_embeddings,
            test_loader=image_dataloader,
            device=device,
            img_size=args.img_size,
            dataset=args.dataset,
        )
        # ========================================================
        if args.visualize:
            visualize(
                masks,
                preds,
                file_names,
                args.save_path,
                args.dataset,
                class_name=class_name,
            )
        class_result_dict = metrics_eval(
            masks,
            labels,
            preds,
            preds_image,
            class_name,
            domain=DOMAINS[args.dataset],
        )
        df.loc[len(df)] = Series(class_result_dict)
    df.loc[len(df)] = df.mean(numeric_only=True)
    df.loc[len(df) - 1]["class name"] = "Average"
    logger.info("final results:\n%s", df.to_string(index=False, justify="center"))


if __name__ == "__main__":
    main()
