# CL_Stock Download Manifest

Downloaded repositories are shallow clones of the current default branch.

## model

| Model | Source | Local path |
| --- | --- | --- |
| Adv-ALSTM | https://github.com/fulifeng/Adv-ALSTM | model/Adv-ALSTM |
| TCN | https://github.com/locuslab/TCN | model/TCN |
| Informer | https://github.com/zhouhaoyi/Informer2020 | model/Informer2020 |
| MASTER | https://github.com/SJTU-DMTai/MASTER | model/MASTER |
| PatchTST | https://github.com/yuqinie98/PatchTST | model/PatchTST |
| iTransformer | https://github.com/thuml/iTransformer | model/iTransformer |

## CL

| Model | Source | Local path |
| --- | --- | --- |
| TS2Vec | https://github.com/zhihanyue/ts2vec | CL/ts2vec |
| SoftCLT | https://github.com/seunghan96/softclt | CL/softclt |
| TF-C | https://github.com/mims-harvard/tfc-pretraining | CL/tfc-pretraining |
| CoST | https://github.com/salesforce/CoST | CL/CoST |
| TNC | https://github.com/sanatonek/TNC_representation_learning | CL/TNC_representation_learning |

## Finance

| Model | Source | Local path |
| --- | --- | --- |
| DTML | https://github.com/simonjisu/DTML-pytorch | Finance/DTML-pytorch |
| GNNHAR | https://github.com/chaozhang-ox/GNNHAR | Finance/GNNHAR |
| StockFormer | https://github.com/gsyyysg/StockFormer | Finance/StockFormer |

## Skipped

| Model | Reason |
| --- | --- |
| LSTM | PyTorch built-in, no external repository to clone |
| Transformer | PyTorch built-in, no external repository to clone |
| GARCH-NN/LSTM | No official repository link provided |
| GINN | No official repository link provided |
| MDGNN | No official repository link provided |

## Notes

- TS2Vec appeared twice in the provided list and was downloaded once.
- The DTML project page was not cloned because the GitHub repository was already downloaded.
- ETT data was downloaded from https://github.com/zhouhaoyi/ETDataset into `data/ETDataset`; central links are under `data/ETT`.
- ETT smoke-run scripts are under `run/`.
