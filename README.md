# GTR+: Generative Retrieval for Unsupervised Text-Based Person Search

<p align="center">
  <a href="https://ieeexplore.ieee.org/abstract/document/11619579/"><strong>Paper</strong></a> ·
  <a href="https://github.com/Flame-Chasers/GTR"><strong>Code</strong></a> ·
  <a href="https://huggingface.co/kismetJ/GTR/tree/main/LargeFine-Person"><strong>LargeFine-Person</strong></a>
</p>

This repository contains the official PyTorch implementation of **Generative Retrieval for Unsupervised Text-Based Person Search**, published in **IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 2026** [[Paper](https://ieeexplore.ieee.org/abstract/document/11619579/)].

**GTR+** is a generation-then-retrieval framework for unsupervised text-based person search (TBPS). It removes the need for expensive human-annotated descriptions by generating diverse pseudo descriptions and learning robust image-text retrieval models from noisy pseudo supervision.

## Highlights

GTR+ combines three key components:

- **Three-tier description generation** for producing fine-grained and stylistically diverse pseudo texts.
- **Adaptive confidence-weighted retrieval learning** for reducing the impact of noisy pseudo supervision.
- **LargeFine-Person**, a large-scale dataset for unsupervised TBPS pre-training.

<p align="center">
  <img src="figs/model-structure.png" alt="The structure of GTR+" width="100%">
</p>


## Updates

- **[2026]** Paper published in IEEE TPAMI.
- **[2026-03-20]** Initial release of code and dataset.
- **[2026-12-24]** Release of code and dataset on [Huggingface](https://huggingface.co/kismetJ/GTR/tree/main).
- ...

## Setup

Our experiments are mainly conducted on NVIDIA L40 GPUs. The code should also run on other GPUs with sufficient memory.

We recommend using Python 3.10:

```bash
git clone https://github.com/Flame-Chasers/GTR.git
cd GTR

conda create -n gtrplus -y python=3.10
conda activate gtrplus
pip install -r requirements.txt
```


## Dataset Preparation

Download the [**CUHK-PEDES**](https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description) dataset, [**ICFG-PEDES**](https://github.com/zifyloo/SSAN) dataset and [**RSTPReid**](https://github.com/NjtechCVLab/RSTPReid-Dataset) dataset.

```
dataset_root/
├── CUHK-PEDES/
│   ├── imgs/
│   │   ├── cam_a/
│   │   ├── cam_b/
│   │   └── ...
│   └── reid_raw.json
├── ICFG-PEDES/
│   ├── imgs/
│   │   ├── test/
│   │   └── train/
│   └── ICFG_PEDES.json
├── RSTPReid/
│   ├── imgs/
│   └── data_captions.json
└── LargeFine-Person/
    ├── imgs/
    ├── LargeFine_Person_qa.json
    ├── LargeFine_Person_com.json
    └── LargeFine_Person_sty.json
```


### LargeFine-Person Dataset

Download [**LargeFine-Person** on Hugging Face](https://huggingface.co/kismetJ/GTR/tree/main/LargeFine-Person). The image archive and three annotation files total 18.12 GB.

| File | Contents | Size |
| --- | ---: | ---: |
| [`imgs.zip`](https://huggingface.co/kismetJ/GTR/resolve/main/LargeFine-Person/imgs.zip?download=true) | 1,203,797 JPEG images | 11.30 GB |
| [`LargeFine_Person_qa.json`](https://huggingface.co/kismetJ/GTR/resolve/main/LargeFine-Person/LargeFine_Person_qa.json?download=true) | 1,190,553 annotations | 3.00 GB |
| [`LargeFine_Person_com.json`](https://huggingface.co/kismetJ/GTR/resolve/main/LargeFine-Person/LargeFine_Person_com.json?download=true) | 1,199,874 annotations | 2.43 GB |
| [`LargeFine_Person_sty.json`](https://huggingface.co/kismetJ/GTR/resolve/main/LargeFine-Person/LargeFine_Person_sty.json?download=true) | 1,198,990 annotations | 1.39 GB |

To download only the dataset with the Hugging Face CLI and extract the images, run the following commands from the directory that contains `dataset_root/`.

```bash
hf download kismetJ/GTR --include 'LargeFine-Person/*' --local-dir dataset_root
unzip -q dataset_root/LargeFine-Person/imgs.zip -d dataset_root/LargeFine-Person
```

For a manual download, save all four files in `dataset_root/LargeFine-Person/` and extract `imgs.zip` there. The archive already contains the `imgs/` directory. Each `file_path` in the JSON files is relative to that directory.

[SHA-256 checksums](https://huggingface.co/kismetJ/GTR/raw/main/SHA256SUMS) are available for all four files.

![Samples of our LargeFine-Person Dataset](figs/LargeFine-samples.png)


## Training and Evaluation

### 1. Configure paths

Edit [`configs/blip_gmm.yaml`](configs/blip_gmm.yaml):

```yaml
val_file: '/path/to/val_file.json'
test_file: '/path/to/test_file.json'
train_file: ['/path/to/train_file.json']

image_root: '/path/to/dataset/images'
checkpoint: '/path/to/checkpoint.pth'
```

Other hyperparameters, including batch size, learning rate, image size, and confidence weighting, are defined in the same configuration file.

### 2. Train

```bash
bash shell/train.sh
```

### 3. Evaluate

```bash
bash shell/eval.sh
```

Before running the scripts, update `OUTPUT_DIR`, `CUDA_VISIBLE_DEVICES`, and `--nproc_per_node` as needed. The current example uses one process for training and four processes for evaluation.

## Main Results

### Unsupervised TBPS Results ([BLIP](https://github.com/salesforce/BLIP) as Baseline)

**CUHK-PEDES**

| Method                                                       |                  Baseline                  | Fine-tuning |    R@1    | R@5       | R@10      | mAP       |                          Checkpoint                          |
| ------------------------------------------------------------ | :----------------------------------------: | :---------: | :-------: | --------- | --------- | --------- | :----------------------------------------------------------: |
| [GTR](https://arxiv.org/abs/2305.12964)                      | [BLIP](https://github.com/salesforce/BLIP) |             |   47.53   | 68.23     | 75.91     | 42.91     |                              /                               |
| [GAAP](https://www.ijcai.org/proceedings/2024/116)           | [BLIP](https://github.com/salesforce/BLIP) |             |   47.64   | 67.79     | 76.08     | 41.28     |                              /                               |
| [MUMA](https://ojs.aaai.org/index.php/AAAI/article/view/32543 ) | [BLIP](https://github.com/salesforce/BLIP) |             |   59.52   | 77.79     | 84.65     | 52.75     |                              /                               |
| **GTR+**                                                     | [BLIP](https://github.com/salesforce/BLIP) |             | **61.35** | **79.35** | **85.75** | **55.75** | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/BLIP/CUHK-PEDES/GTR%2B/checkpoint_best.pth?download=true)** |
| **GTR+ (Pre-trained)**                                       | [BLIP](https://github.com/salesforce/BLIP) |      ✗      | **62.65** | **78.80** | **84.76** | **55.27** | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/BLIP/CUHK-PEDES/pretrained/checkpoint_best.pth?download=true)** |
| **GTR+ (Pre-trained)**                                       | [BLIP](https://github.com/salesforce/BLIP) |      ✓      | **64.65** | **80.72** | **86.78** | **58.67** | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/BLIP/CUHK-PEDES/finetuned/checkpoint_best.pth?download=true)** |

**ICFG-PEDES**

| Method                                                       |                  Baseline                  | Fine-tuning |    R@1    | R@5       | R@10      | mAP       |                          Checkpoint                          |
| ------------------------------------------------------------ | :----------------------------------------: | :---------: | :-------: | --------- | --------- | --------- | :----------------------------------------------------------: |
| [GTR](https://arxiv.org/abs/2305.12964)                      | [BLIP](https://github.com/salesforce/BLIP) |             |   28.25   | 45.21     | 53.51     | 13.82     |                              /                               |
| [GAAP](https://www.ijcai.org/proceedings/2024/116)           | [BLIP](https://github.com/salesforce/BLIP) |             |   27.12   | 44.91     | 53.56     | 11.43     |                              /                               |
| [MUMA](https://ojs.aaai.org/index.php/AAAI/article/view/32543 ) | [BLIP](https://github.com/salesforce/BLIP) |             |   38.11   | 56.01     | 63.96     | 19.02     |                              /                               |
| **GTR+**                                                     | [BLIP](https://github.com/salesforce/BLIP) |             | **47.81** | **64.97** | **71.94** | **28.75** | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/BLIP/ICFG-PEDES/GTR%2B/checkpoint_best.pth?download=true)** |
| **GTR+ (Pre-trained)**                                       | [BLIP](https://github.com/salesforce/BLIP) |      ✗      | **47.53** | **64.32** | **71.39** | **25.38** | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/BLIP/ICFG-PEDES/pretrained/checkpoint_best.pth?download=true)** |
| **GTR+ (Pre-trained)**                                       | [BLIP](https://github.com/salesforce/BLIP) |      ✓      | **52.78** | **67.94** | **73.91** | **33.99** | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/BLIP/ICFG-PEDES/finetuned/checkpoint_best.pth?download=true)** |

**RSTPReid**

|                            Method                            |                  Baseline                  | Fine-tuning |       R@1 |       R@5 |      R@10 | mAP       |                          Checkpoint                          |
| :----------------------------------------------------------: | :----------------------------------------: | :---------: | --------: | --------: | --------: | --------- | :----------------------------------------------------------: |
|           [GTR](https://arxiv.org/abs/2305.12964)            | [BLIP](https://github.com/salesforce/BLIP) |             |     45.60 |     70.35 |     79.95 | 33.30     |                              /                               |
|      [GAAP](https://www.ijcai.org/proceedings/2024/116)      | [BLIP](https://github.com/salesforce/BLIP) |             |     44.45 |     65.15 |     75.30 | 31.21     |                              /                               |
| [MUMA](https://ojs.aaai.org/index.php/AAAI/article/view/32543 ) | [BLIP](https://github.com/salesforce/BLIP) |             |     54.35 |     76.05 |     83.65 | 40.50     |                              /                               |
|                           **GTR+**                           | [BLIP](https://github.com/salesforce/BLIP) |             | **54.75** | **75.15** | **83.50** | **43.79** | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/BLIP/RSTPReid/GTR%2B/checkpoint_best.pth?download=true)** |
|                    **GTR+ (Pre-trained)**                    | [BLIP](https://github.com/salesforce/BLIP) |      ✗      | **52.00** | **74.05** | **82.35** | **38.72** | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/BLIP/RSTPReid/pretrained/checkpoint_best.pth?download=true)**                     |
|                    **GTR+ (Pre-trained)**                    | [BLIP](https://github.com/salesforce/BLIP) |      ✓      | **55.70** | **76.55** | **84.25** | **43.86** | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/BLIP/RSTPReid/finetuned/checkpoint_best.pth?download=true)** |



### Supervised TBPS Results ([IRRA](https://github.com/anosorae/IRRA/tree/main) as Baseline)

**CUHK-PEDES**

| Method   |                      Baseline                      | Fine-tuning | R@1   | R@5   | R@10  | mAP   |                          Checkpoint                          |
| -------- | :------------------------------------------------: | :---------: | ----- | ----- | ----- | ----- | :----------------------------------------------------------: |
| **GTR+** | [IRRA](https://github.com/anosorae/IRRA/tree/main) |             | 59.44 | 78.54 | 85.22 | 54.11 | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/IRRA/CUHK-PEDES/GTR%2B/best0.pth?download=true)** |
| **GTR+** | [IRRA](https://github.com/anosorae/IRRA/tree/main) |      ✓      | 77.13 | 90.82 | 94.49 | 68.37 | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/IRRA/CUHK-PEDES/finetuned/best0.pth?download=true)** |

**ICFG-PEDES**

| Method   |                      Baseline                      | Fine-tuning | R@1   | R@5   | R@10  | mAP   |                          Checkpoint                          |
| -------- | :------------------------------------------------: | :---------: | ----- | ----- | ----- | ----- | :----------------------------------------------------------: |
| **GTR+** | [IRRA](https://github.com/anosorae/IRRA/tree/main) |             | 43.77 | 60.77 | 68.05 | 22.30 | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/IRRA/ICFG-PEDES/GTR%2B/best1.pth?download=true)** |
| **GTR+** | [IRRA](https://github.com/anosorae/IRRA/tree/main) |      ✓      | 67.80 | 82.81 | 87.66 | 41.00 | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/IRRA/ICFG-PEDES/finetuned/best1.pth?download=true)** |

**RSTPReid**

| Method   |                      Baseline                      | Fine-tuning | R@1   | R@5   | R@10  | mAP   |                          Checkpoint                          |
| -------- | :------------------------------------------------: | :---------: | ----- | ----- | ----- | ----- | :----------------------------------------------------------: |
| **GTR+** | [IRRA](https://github.com/anosorae/IRRA/tree/main) |             | 50.45 | 73.45 | 82.35 | 37.68 | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/IRRA/RSTPReid/GTR%2B/best2.pth?download=true)** |
| **GTR+** | [IRRA](https://github.com/anosorae/IRRA/tree/main) |      ✓      | 69.05 | 86.90 | 92.25 | 54.19 | **[Download](https://huggingface.co/kismetJ/GTR/resolve/main/ckpts/IRRA/RSTPReid/finetuned/best2.pth?download=true)** |



## More Examples

More qualitative examples of generated descriptions and retrieval results are shown below.

![More Examples](figs/examples.png)



## Citation

If you find this code useful for your research, please cite our paper.

```bibtex
@ARTICLE{11619579,
  author={Ye, Mang and Ji, Yucheng and Bai, Yang and Cao, Min and Chai, Siyuan and Du, Bo and Zhang, Min},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence}, 
  title={Generative Retrieval for Unsupervised Text-Based Person Search}, 
  year={2026},
  volume={},
  number={},
  pages={1-17},
  keywords={Modeling;Training;Conferences;Learning (artificial intelligence);Machining;Computers;Machine intelligence;Noise measurement;Pattern analysis;Text to image;Image captioning;person re-identification;text-based person search;unsupervised learning},
  doi={10.1109/TPAMI.2026.3713379}}
```

