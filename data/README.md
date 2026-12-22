# Dataset Directory

Place the downloaded Kaggle CSV file here before building the vector index.

## Expected Dataset

- **Dataset:** Best Books (10k) Multi-Genre Data (by `ishikajohari` on Kaggle)
- **Licence check:** Verify the dataset licence on its Kaggle page before committing or redistributing the CSV in a public repository. If public redistribution is restricted, keep the CSV out of git (`.gitignore` already excludes `data/*.csv`) or switch to a CC0 dataset such as *GoodReads Best Books*.

## Build the Index

```bash
python scripts/build_index.py --input data/goodreads_data.csv
```

This generates `data/vectors.npy` and `data/books.json` (both excluded from git by default).
