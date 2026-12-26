# Channel Charting

This is an archived 2020 student project that uses deep learning to estimate where a radio receiver is from its wireless channel measurements, for readers interested in channel charting or in how the experiments were done.

Evangelos Stavropoulos wrote it as a personal research project during a master's degree in Communications and Systems Engineering at the Technical University of Denmark (DTU). The code dates from January to March 2020. It is kept as a historical record and is not maintained. In the later cleanup, only paths, documentation and unneeded files changed; the models and the recorded results did not.

## What it does

The input is simulated (ray-traced) radio data for many receiver positions: the channel impulse response on 16 antenna channels (4x4) and the angles of arrival. The project tries several ways to turn that data into a position or a map:

| Approach | Where |
| --- | --- |
| Supervised classifier: predicts which zone of the map the receiver is in. The zones come from running k-means on the positions. | `src/train_classifier.py`, `notebooks/SupervisedClassifcation.ipynb` |
| Supervised regressor: predicts the receiver's x and y position. | `src/models/supervised_regressor.py`, `notebooks/Supervised.ipynb` |
| Semi-supervised classifier (self-training): trains on a small labelled set, then repeatedly adds its most confident predictions as labels. | `src/semi_supervised.py`, `notebooks/SemiSupervised.ipynb` |
| Semi-supervised classifier (mean teacher). | `notebooks/SemiSupervisedMeanTeacher.ipynb` |
| Siamese network trained with a Sammon mapping loss, which needs no position labels. | `src/train_siamese.py`, `src/models/siamese.py` |
| Autoencoder that also predicts zones (two losses). | `notebooks/AutoencoderPlusDoubleLoss.ipynb` |
| Variational autoencoder. Training was interrupted and the loss was not falling. | `notebooks/Variational Ae.ipynb` |

The other notebooks explore the data. `src/utils/metrics.py` contains the trustworthiness and continuity measures.

![Two scatter plots of test positions coloured by zone. Left: zones predicted by the semi-supervised classifier. Right: actual zones.](docs/images/semi-supervised-zones.png)

*Test positions coloured by zone, taken from `notebooks/SemiSupervised.ipynb`. Left: predicted with 2,500 labelled samples plus self-training. Right: actual zones. Accuracy is 0.74.*

## Recorded results

These accuracies come from outputs saved in the notebooks. They have not been reproduced since.

| Zones | Method | Labelled samples | Test accuracy | Source |
| --- | --- | --- | --- | --- |
| 4 | Supervised classifier | about 15,900 | 0.78 | `SemiSupervised.ipynb` at commit `dd90bc2` |
| 4 | Self-training classifier | 2,500 | 0.72 | same notebook, same test set |
| 8 | Supervised classifier | about 15,900 | 0.77 | `SupervisedClassifcation.ipynb` at commit `dd90bc2` |
| 8 | Self-training classifier | 2,500 | 0.66 | `SemiSupervised.ipynb` at commit `3be4c7d` |
| 3 | Self-training classifier | 2,500 | 0.74 | current `SemiSupervised.ipynb` |
| 8 | Mean teacher classifier (training interrupted) | 888 | 0.58 | current `SemiSupervisedMeanTeacher.ipynb` |
| 8 | Autoencoder with two losses | about 17,800 | 0.61 | current `AutoencoderPlusDoubleLoss.ipynb` |

2,500 samples are about 11 to 12% of the data. On the one direct comparison (4 zones), self-training was about 6 percentage points below full supervision. An earlier version of this README compared the semi-supervised classifier with the regressor. No saved output supports that: the notebooks contain no regressor score, and the two models solve different tasks.

To see an older notebook: `git show dd90bc2:notebooks/SemiSupervised.ipynb`.

## Quick example

The dataset is not included, but you can load the saved regressor and check its input and output shapes with random numbers. From the repository root (checked with Python 3.11 and a current PyTorch):

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch numpy scikit-learn tqdm
```

```python
import torch
from src.models.supervised_regressor import Regressor

model = Regressor(channels=84)
# The file is a pickle from PyTorch 1.4, so recent versions need weights_only=False.
state = torch.load("trained_models/supervised_model.pkl", weights_only=False)
model.load_state_dict(state)

x = torch.randn(4, 84, 50)  # 4 samples, 84 channels, 50 frequency points
print(model(x).shape)       # torch.Size([4, 2]): standardised x and y
```

## Running the training scripts

You need the 2020 package versions, because later versions of seaborn and other packages changed their interfaces. They need Python 3.8 on an x86-64 machine:

```bash
pip install numpy==1.18.1 scipy==1.4.1 scikit-learn==0.22.1 matplotlib==3.1.3 seaborn==0.10.0 pandas==1.0.1 pillow==7.0.0 torch==1.4.0 tqdm==4.42.1
```

You also need the data, as NumPy files in `Data/RayTracingData/`:

| File | Shape (N = number of positions) |
| --- | --- |
| `Remcom_4x4_IR_100taps.npy` | N x 16 x 100, complex |
| `Remcom_4x4_AoA_phi.npy`, `Remcom_4x4_AoA_theta.npy` | N x 16 x 40 |
| `Remcom_4x4_rxpos.npy` | one row per position, x and y first |
| `Remcom_4x4_txpos.npy` | transmitter positions, x and y first |

Then run a script from inside `src/`, because the data paths are relative:

```bash
cd src
python semi_supervised.py
```

`train_classifier.py` and `train_siamese.py` also need `wandb` (0.8.26 was used). Set `WANDB_MODE=dryrun` to log locally without an account. During the cleanup, all three scripts were checked to run to the end with these versions on random data of the right shape, not on the real dataset. The full list of recorded versions is in [docs/environment-2020.md](docs/environment-2020.md).

## How it works

1. Take the Fourier transform of the impulse response and keep every second point.
2. Standardise the data, split it into real and imaginary parts, and stack the angles of arrival as extra channels. This gives 84 channels of 50 points per position.
3. Pass it through three 1D convolution layers and three linear layers. The classifier and the regressor share this design and differ in the size of the output layer and the dropout rate.
4. For self-training, train on the labelled samples, label the remaining samples, add the 100 most confident predictions (250 in the notebook) to the training set, and repeat. The two older notebook versions in the results table used a confidence threshold instead of a fixed number.

The papers behind the project are listed in [docs/references.md](docs/references.md).

## Limitations

- **The data is missing.** The Remcom ray-tracing files and the measurement data used in `1.0-initial-data-exploration.ipynb` are not in the repository, and their source and licence are not recorded. The results cannot be reproduced without them.
- **Results are likely to be optimistic.** The classifiers used the test set for early stopping too, and scaling used the whole dataset. Each result is a single run.
- **Dropout stays on during evaluation.** The models call `F.dropout` without `training=self.training`, so predictions vary between calls even after `model.eval()`.
- **Angle features are shifted.** `zero_padding_as` pads every axis, including the sample axis, so each angle-of-arrival row is paired with the channel data of the position five rows later.
- **Siamese settings are swapped.** `train_siamese.py` passes strides and kernel sizes in the opposite order to the one `SiameseNN` expects.
- `src/sweep.yaml` names a `train.py` that no longer exists.
- Some notebooks were saved with cells run out of order, and `ExploringWithFFt.ipynb` uses variables that it no longer defines.

These faults are left in place because the recorded results were produced with this code.

## Tests

There are no automated tests.

## Licence

MIT. See [LICENSE](LICENSE).
