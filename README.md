# How much fade margin does an indoor LoRaWAN link need?

[![Dataset](https://img.shields.io/badge/dataset-Zenodo-1682D4?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.15349730)
[![Data paper](https://img.shields.io/badge/data%20paper-IEEE%20Access-00629B?logo=ieee&logoColor=white)](https://doi.org/10.1109/ACCESS.2025.3569164)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-3DA639)](LICENSE)

[Findings](#findings) · [Your own links](#your-own-links) · [Start here](#start-here) · [Reproduce](#reproduce) · [Dataset](#dataset) · [Cite](#cite)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fade-margin-dark.svg">
  <img src="docs/assets/fade-margin-light.svg" width="100%" alt="Animation. Six devices on an office floor send packets to one gateway. With building, channel, and sensor inputs, a predictor needs a 99% fade margin of 18.3 dB. With the link's earlier packets it needs 7.7 dB, and with a margin that follows the link 4.0 dB. On the day shown, 12 of 1,422 packets exceed that margin.">
</picture>

It depends on what the predictor knows. The fade margin is the reserve above the predicted path loss, here large enough for 99% of the packets. One gateway recorded 2,660,274 packets from six devices on an office floor in one year. The models learn from the first 80% of them and are tested on the last 20%.

## Findings

- **What the predictor knows matters more than the model.** With building, channel, and sensor inputs, six machine learning families and the best of five propagation models all need 17.8 to 18.5 dB. With the link's earlier packets, the six families need 7.7 to 9.7 dB.
- **Most of the gain needs no machine learning.** The link's mean path loss over the previous hour alone lowers the margin to 10.6 dB.
- **Indoor air adds almost nothing.** Temperature, humidity, pressure, CO<sub>2</sub>, and PM<sub>2.5</sub> lower the error of a static model by about 0.1 dB, and by less than 0.001 dB once the link's history is known.
- **History carries over to new links; static models do not.** On a link left out of training, the error of the models with history grows by at most 0.02 dB on average, that of the static models by 1.9 to 6.3 dB. On two public datasets, link history also cuts the margin to about half.
- **A smaller reserve can cover more packets.** The reference algorithm for adaptive data rate allows for 10 dB more path loss than the best of the last 20 packets had. That is 6.6 dB above the previous hour's mean and covers 98.7% of the packets. The margin that follows the link covers 99.3% with 4.0 dB, or with 4.5 dB if the channel of the next packet is unknown, as it is to a network server.

Apart from the two public datasets, all of this comes from six links to one gateway on one floor.

## Your own links

A margin for any path loss predictor takes one line. It needs the measured and the predicted path loss, in dB, of packets that the predictor was not fitted on:

```python
from margin_tools import shift_pooled

margin = shift_pooled(measured - predicted, 0.99)    # dB to add to the prediction
```

`margin_tools.py` also has margins by operating state and one that adapts after every packet.

## Start here

| To see | Open |
|---|---|
| every model on every set of inputs | [`15_Information_by_Family`](notebooks/15_Information_by_Family.ipynb) |
| how the margins are calibrated and tested | [`16_Margin_Calibration`](notebooks/16_Margin_Calibration.ipynb) |
| the comparison with adaptive data rate | [`17_ADR_Estimators`](notebooks/17_ADR_Estimators.ipynb) |
| the dataset, the selected settings, and the software | [`22_Paper_Tables`](notebooks/22_Paper_Tables.ipynb) |
| how the animation above is drawn | [`25_Summary_Animation`](notebooks/25_Summary_Animation.ipynb) |

The notebooks show the reported run, and `CV_Results/`, `FM_Results/`, and `Shadow_Results/` hold its numbers, so the results can be read without running anything.

<details>
<summary>All 26 notebooks by topic</summary>

| Topic | Notebooks |
|---|---|
| Split and folds | [00](notebooks/00_Data_Preparation.ipynb) |
| Static models | [01](notebooks/01_Empirical_PLMs.ipynb) propagation models · [02](notebooks/02_MLR.ipynb) Lasso · [03](notebooks/03_RF.ipynb) random forest · [04](notebooks/04_XGBoost.ipynb) XGBoost · [05](notebooks/05_LightGBM.ipynb) LightGBM · [06](notebooks/06_kNN.ipynb) *k*-NN · [07](notebooks/07_ANN.ipynb) neural network |
| Their comparison | [10](notebooks/10_General_Comparisons.ipynb) searches · [11](notebooks/11_Bootstrap_Model_Comparison.ipynb) paired bootstrap · [18](notebooks/18_Feature_Groups.ipynb) input groups · [20](notebooks/20_Error_Metrics.ipynb) error metrics |
| Residuals and margins | [08](notebooks/08_Shadow_Fading.ipynb) distribution · [09](notebooks/09_Fade_Margins.ipynb) margins |
| Link history | [12](notebooks/12_History_Features.ipynb) inputs · [13](notebooks/13_History_Models.ipynb) models · [14](notebooks/14_History_kNN.ipynb) *k*-NN · [15](notebooks/15_Information_by_Family.ipynb) every family, unseen links · [23](notebooks/23_History_Retuning.ipynb) re-tuning |
| Margins in operation | [16](notebooks/16_Margin_Calibration.ipynb) calibration · [17](notebooks/17_ADR_Estimators.ipynb) adaptive data rate · [24](notebooks/24_Server_Side_Margins.ipynb) what a network server knows |
| Public datasets | [19](notebooks/19_Medellin_Ladder.ipynb) Medellín · [21](notebooks/21_UVA_Ladder.ipynb) University of Virginia |
| Tables and pictures | [22](notebooks/22_Paper_Tables.ipynb) tables · [25](notebooks/25_Summary_Animation.ipynb) the animation above |

Shared code: `history_features.py` (inputs from earlier packets), `margin_tools.py` (margins and their tests), `residual_distribution.py` (mixtures), `paper_figures.py` (figure style).

</details>

## Reproduce

```bash
git clone https://github.com/nahshonmokua/LoRaWAN-IndoorPathLossModeling-ML && cd LoRaWAN-IndoorPathLossModeling-ML
python3.12 -m venv .venv && source .venv/bin/activate && python -m pip install -r requirements.txt
python -m ipykernel install --user --name lorawan-pathloss --display-name "Python (LoRaWAN path loss)"
bash get_data.sh    # the measurements from Zenodo into Data_Files/, checked by MD5
bash run_all.sh     # every notebook in order, in place
```

A full run takes about 50 h on 32 cores with 60 GB of RAM and one RTX 5090, 21.5 h of them for the *k*-NN search. LightGBM fits, and GPU fits of XGBoost and *k*-NN, differ in the last digits between runs.

<details>
<summary>Second environment, for notebooks 06 and 14 (RAPIDS)</summary>

```bash
python3.12 -m venv .venv-rapids && source .venv-rapids/bin/activate
python -m pip install -r requirements-rapids-cu12.txt
python -m ipykernel install --user --name lorawan-pathloss-rapids --display-name "Python (LoRaWAN path loss, RAPIDS)"
```

</details>

## Dataset

`get_data.sh` fetches file 3 of version 4 of the [dataset](https://doi.org/10.5281/zenodo.23496955): one row per packet, with RSSI, SNR, transmit power, path loss, and five sensor readings. The [data pipeline](https://github.com/nahshonmokua/LoRaWAN-Indoor-PathLoss-Dataset-IEEEACCESS) builds it from the raw export. For some packets at SF11 and SF12, the gateway misreports the RSSI; notebook 22 gives the size of the effect.

<details>
<summary>Files of the two public datasets, for notebooks 19 and 21</summary>

They go into `Data_Files/` by hand:

| Dataset | File | MD5 |
|---|---|---|
| [Medellín](https://github.com/magonzalezudem/MDPI_LoRaWAN_Dataset_With_Environmental_Variables) | `LoRaWAN_PathLossMeasurements.csv` | `ef542e002074c4d7679c080d0bd7d590` |
| [University of Virginia](https://doi.org/10.18130/V3/RFTICK) | `uva_lorawan/lorawan_combined_dataset.parquet` | `2489bbacccbb2b23aaba15e6f377f796` |
| | `uva_lorawan/deployment_weather.parquet` | `1d2e656bce1a12a34cd13457e595455f` |

</details>

## Cite

For the measurements, cite the data paper:

> N. M. Obiri and K. Van Laerhoven, “A Comprehensive Data Description for LoRaWAN Path Loss Measurements in an Indoor Office Setting: Effects of Environmental Factors,” *IEEE Access*, vol. 13, pp. 83148–83170, 2025. https://doi.org/10.1109/ACCESS.2025.3569164

For the code, use [`CITATION.cff`](CITATION.cff). The code is under the [MIT License](LICENSE), the dataset under CC BY 4.0.
