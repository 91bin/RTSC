# Data Manifest

Central data root:

```text
/data/cl_stock
```

Datasets:

| Dataset | Path | Notes |
| --- | --- | --- |
| ACL18 | `/data/cl_stock/ACL18` | StockNet/ACL18 data from Adv-ALSTM repository |
| KDD17 | `/data/cl_stock/KDD17` | KDD17 data from Adv-ALSTM/DTML repositories |
| NDX100 | `/data/cl_stock/NDX100` | DTML official `data.zip` |
| CSI300 | `/data/cl_stock/CSI300` | DTML official `data.zip` |
| NI225 | `/data/cl_stock/NI225` | DTML official `data.zip` |
| FTSE100 | `/data/cl_stock/FTSE100` | DTML official `data.zip` |

Compatibility aliases:

```text
/data/cl_stock/acl18 -> ACL18
/data/cl_stock/kdd17 -> KDD17
/data/cl_stock/ndx100 -> NDX100
/data/cl_stock/csi300 -> CSI300
/data/cl_stock/ni225 -> NI225
/data/cl_stock/ftse100 -> FTSE100
/data/cl_stock/stocknet-dataset -> ACL18/stocknet-dataset
```

Original embedded repo data directories were moved under:

```text
/data/cl_stock/_repo_data_originals
```

Download cache:

```text
/data/cl_stock/_downloads/dtml_data.zip
/data/cl_stock/_downloads/dtml_data_extracted
```
