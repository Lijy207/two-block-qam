# Rating data for the full reproduction

The four-task circuit and the label-access comparison can run immediately after installing NumPy. For the public-rating experiments, obtain the two original archives and keep them on your computer. The software license covers the authors’ implementation and gate lists. The upstream providers specify how their rating data may be used and distributed.

| Original archive | Source and citation | SHA-256 of the version used |
| --- | --- | --- |
| `ml-100k.zip` | [GroupLens MovieLens 100K](https://grouplens.org/datasets/movielens/100k/). See the [100K usage terms](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt), including permission for redistribution. Cite F. M. Harper and J. A. Konstan, [The MovieLens Datasets](https://doi.org/10.1145/2827872). | `50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229` |
| `filmtrust.zip` | Follow the FilmTrust download on [Guibing Guo’s LibRec datasets page](https://guoguibing.github.io/librec/datasets.html). The archive README specifies research use and requests citation of G. Guo, J. Zhang and N. Yorke-Smith, *A Novel Bayesian Similarity Measure for Recommender Systems*, IJCAI (2013). | `de4a55cb4ae26f663d88e9ad1ba1fae2d0d6d7a7499e37dc5245bab470c2d13c` |

Run the following from the repository root. Substitute the paths to your original downloads. The preparation command operates offline, checks both archives and builds the three derived fixtures for the phase and precision experiments.

```console
python tools/prepare_data.py --movielens "/path/to/ml-100k.zip" --filmtrust "/path/to/filmtrust.zip"
python -B -X utf8 verify.py --full --output-dir reproduced
```

Preparation reconstructs the synthetic and MovieLens local-graph inputs from the published split definitions, masks and seeds. Five local files, including the two downloaded archives, must match the fingerprints in `tools/prepare_data.py`. If a digest differs, check the dataset name, version and original archive. A repacked ZIP will have a different digest. Re-running preparation checks any existing copy. Git ignores the download directory, reconstructed inputs and local run outputs.

The ten rating splits use five-level scores. FilmTrust is first deduplicated by user/item pair by averaging and then discretized at 1.2, 1.9, 2.6 and 3.3. Each split keeps evaluation items and users present in training. The split identifiers original, new, confirmation, independent and fifth denote partitions 1 to 5 in that order. The full rating comparison reports aggregate scores to six decimals. The live input loader and seeds are in `02_coherent_prediction_and_ratings/public_inputs.py`.
