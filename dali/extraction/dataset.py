# %%
from collections import defaultdict
import json
import os
from pathlib import Path
from typing import Literal, Union

from torch.utils.data import Dataset

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths


# %%
# NOTE : in query mode, some drawings have no caption (263 appnums with captions vs. 269 appnums with images)


TARGET_DATASET_CONFIGS = {
    "target": "target_patents_segmented",
    "target_candidate_pool": "target_candidate_pool_deeppatent2_20",
}


class OfficeActionDataset(Dataset):
    def __init__(
        self,
        mode: Literal[
            "query",
            "target",
            "target_raw",
            "target_candidate_pool",
        ],
        rejection_type: Literal["102", "103"] = "103",
        dataset_dir: Union[Path, str] = paths.BENCHMARK_DIR,
    ):
        self.dataset_path = Path(f"{dataset_dir}/oa-{rejection_type}-pair")
        self.mode = mode

        if self.mode == "query":
            gt_file_path = (
                self.dataset_path / f"citation_{rejection_type}_design_pairs.json"
            )
            image_path = self.dataset_path / "query_patents" / "DRW_images_crops"
            caption_json_path = (
                self.dataset_path / "query_patents" / "fig_captions_llm_results.json"
            )

            drw_paths_by_appnum = {}
            captions_by_appnum = {}
            titles_by_appnum = {}

            appnums = sorted(os.listdir(image_path))
            with open(gt_file_path, "r") as gt_f:
                gt_pairs = json.load(gt_f)
            gt_patents_by_appnum = {appnum: gt_pairs[appnum] for appnum in appnums}

            for appnum in appnums:
                fig_dict = {}
                for filename in os.listdir(image_path / appnum):
                    fig_name = filename.split(".png")[0]
                    fig_path = image_path / appnum / f"{fig_name}.png"
                    fig_dict[fig_name] = str(fig_path)
                drw_paths_by_appnum[appnum] = fig_dict

                with open(caption_json_path, "r") as f:
                    llm_caption = json.load(f)
                    if llm_caption.get(appnum):
                        captions_by_appnum[appnum] = llm_caption[appnum]["captions"]
                        titles_by_appnum[appnum] = llm_caption[appnum][
                            "invention_title"
                        ]
                    else:
                        captions_by_appnum[appnum] = {}
                        titles_by_appnum[appnum] = ""

            self.appnums = appnums
            self.gt_patents_by_appnum = gt_patents_by_appnum
            self.drw_paths_by_appnum = drw_paths_by_appnum
            self.captions_by_appnum = captions_by_appnum

        elif self.mode == "target_raw":
            target_path = self.dataset_path / "target_patents"
            appnums = sorted(os.listdir(target_path))

            drw_paths_by_appnum = {}
            spec_paths_by_appnum = {}
            for appnum in appnums:
                sub_dirs = [p for p in (target_path / appnum).iterdir() if p.is_dir()]
                assert len(sub_dirs) == 1, "The number of sub-directory must be one."

                drw_paths_by_appnum[appnum] = [
                    str(p) for p in (target_path / appnum / sub_dirs[0]).glob("*.png")
                ]
                spec_docs = list((target_path / appnums[0] / sub_dirs[0]).glob("*.XML"))
                assert len(spec_docs) == 1, "The number of spec document must be one."
                spec_paths_by_appnum[appnum] = str(spec_docs[0])

            self.appnums = appnums
            self.drw_paths_by_appnum = drw_paths_by_appnum
            self.spec_paths_by_appnum = spec_paths_by_appnum

        elif self.mode in TARGET_DATASET_CONFIGS:
            target_root = TARGET_DATASET_CONFIGS[self.mode]
            image_path = self.dataset_path / target_root / "DRW_images_crops"
            caption_json_path = (
                self.dataset_path / target_root / "fig_captions_llm_results.json"
            )

            with open(caption_json_path, "r") as f:
                caption_json = json.load(f)

            drw_paths_by_appnum = {}
            captions_by_appnum = {}

            appnums = sorted(os.listdir(image_path))

            for appnum in appnums:
                fig_dict = {}
                segmented_dir = image_path / appnum / "Segmentednew"
                if segmented_dir.exists():
                    for filename in os.listdir(segmented_dir):
                        if filename.endswith(".png"):
                            fig_name = filename.split(".png")[0]
                            fig_path = segmented_dir / filename
                            fig_dict[fig_name] = str(fig_path)
                drw_paths_by_appnum[appnum] = fig_dict

                captions_by_appnum[appnum] = caption_json.get(appnum, {}).get(
                    "captions", {}
                )

            self.appnums = appnums
            self.drw_paths_by_appnum = drw_paths_by_appnum
            self.captions_by_appnum = captions_by_appnum

    def __getitem__(self, index):
        appnum = self.appnums[index]

        if self.mode == "query":
            fig_names = list(self.drw_paths_by_appnum[appnum].keys())
            fig_captions = defaultdict(str, self.captions_by_appnum[appnum])
            return {
                "appnum": appnum,
                "fig_names": fig_names,
                "drawings": list(self.drw_paths_by_appnum[appnum].values()),
                "captions": [fig_captions[fig_name] for fig_name in fig_names],
                "target_dict": self.gt_patents_by_appnum[appnum],
            }

        elif self.mode == "target_raw":
            with open(
                self.spec_paths_by_appnum[appnum], "r", encoding="utf-8"
            ) as spec_f:
                spec = spec_f.read()

            return {
                "appnum": appnum,
                "drawings": self.drw_paths_by_appnum[appnum],
                "spec": spec,
            }

        elif self.mode in TARGET_DATASET_CONFIGS:
            fig_names = list(self.drw_paths_by_appnum[appnum].keys())
            fig_captions = defaultdict(str, self.captions_by_appnum[appnum])
            return {
                "appnum": appnum,
                "fig_names": fig_names,
                "drawings": list(self.drw_paths_by_appnum[appnum].values()),
                "captions": [fig_captions[fig_name] for fig_name in fig_names],
            }

    def __len__(self):
        return len(self.appnums)


# %%
