# TALNet for AudioSet

This repository now contains only the TALNet implementation for sound event detection with **presence/absence labeling** on **[Google Audio Set](https://research.google.com/audioset/)** (Chapter 3.3 of [Polyphonic Sound Event Detection with Weak Labeling](http://www.cs.cmu.edu/~yunwang/papers/cmu-thesis.pdf)).

## Prerequisites

Hardware:
* A GPU
* Large storage (1 TB recommended)

Software:
* Python 2.7
* PyTorch (I used version 0.4.0a0+d3b6c5e)
* numpy, scipy, [joblib](https://pypi.org/project/joblib/)

## Quick Start

```bash
# Clone the repository
git clone https://github.com/MaigoAkisame/cmu-thesis.git
cd cmu-thesis

# Place AudioSet features under data/audioset (see Data section below)

# Train TALNet with default settings
python train.py            # Needs to run on a GPU

# Download and evaluate the published TALNet model
./eval-TALNet.sh           # Needs to run on a GPU for the first time
```

## Organization of the Repository

### Code layout

All code now lives at the repository root:

* `Net.py` defines the TALNet architecture (you don't need to execute this script directly);
* `train.py` trains the network;
* `eval.py` evaluates the network's performance and is used by `eval-TALNet.sh` to fetch the released checkpoint;
* `util_in.py` implements data balancing so each minibatch contains roughly equal numbers of recordings for each event type.

The `train.py` and `eval.py` scripts accept many command line arguments for model architecture and training hyperparameters. If you encounter "out of memory" errors, reduce the batch size.

### Data

This repository no longer bundles a download script. The code expects **AudioSet** feature files and normalizer statistics to be available under `data/audioset`:

* Matlab data files (with the `.mat` extension) that store the filterbank features and ground truth labels;
* `normalizer.pkl` containing `(mu, sigma)` for z-score normalization.

Each Matlab file contains three matrices:

* `feat`: Filterbank features, a float32 array of shape (n, 400, 64) (n recordings, 400 frames, 64 frequency bins);
* `labels`:
  * Presence/absence labeling, a boolean array of shape (n, m) (n recordings, m event types), or
  * Strong labeling, a boolean array of shape (n, 100, m) (n recordings, 100 frames, m event types);
* `hashes`: A character array of size (n, 11), containing the YouTube hash IDs of the recordings.

Training recordings are organized by class (so data balancing can be done easily), and each Matlab file contains up to 101 recordings. Validation and test/evaluation recordings are stored in Matlab files that contain up to 500 recordings each.

Because the data is so huge, I do not provide the code for downloading the raw data, extracting features, and organizing the features and labels into Matlab data files. The whole process took me more than a month and endless babysitting!

## Citing

If you use this code in your research, please cite my PhD thesis:

* Yun Wang, "Polyphonic sound event detection with weak labeling", PhD thesis, Carnegie Mellon University, Oct. 2018.

and/or the following publication:

* Yun Wang, Juncheng Li and Florian Metze, "A comparison of five multiple instance learning pooling functions for sound event detection with weak labeling," arXiv e-prints, Oct. 2018. [Online]. Available: <http://arxiv.org/abs/1810.09050>.
