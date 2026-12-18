# Comparison of phase-based Functional Connectivity (FC) measures

This repository contains the code for computing FC as in [1] and comparing the different FC measures.

After downloading this repository, open it e.g. in VS Code.


## Using your own data

You can set the path to your data in `scripts/pipeline_config.py`.


In general, the folder structure is like this: There is a folder `data/dataset_name`, which has the following subfolders:
- `01_raw`: This is where your raw data lies. We assume that data is stored as in the EEG-BIDS standard: `raw/subject_id/eeg/subject_id_recording_suffix.raw_suffix`, where `recording_suffix` and `raw_suffix` can be set in the config file. If the data is not stored in this format, the code to load the data in `run_preprocessing.py` needs to be modified.
- `02_preprocessed`, `03_FC`, `04_alpha_power`, `05_alpha_power_corrected_FC`, `06_clustering_results`: The data in these folders is computed by our code. If you prefer to use your own preprocessed data, you can directly specify the path for the preprocessed `.fif` files in the config file and only compute the content of the following folders (see below how).
- On this same folder level, there should also be a file that contains the age for each subject, which is assumed to have columns `participant_id` and `age`.


## Computing results

Defaults and all available parameters are defined in `scripts/pipeline_config.py` and can be directly modified in that file.
Note that you may need to adapt some parameters, e.g., the names of your annotations, suffixes, name of and columns in participants info file, ...

First, install the necessary packages from the terminal, in the repository root folder, using:
```bash
pip install -r requirements.txt
```
Then, run (Python 3.10 or later):
```bash
python -m scripts.run_all
```
Each individual step can also be run, for example:
```bash
python -m scripts.run_preprocessing`
```

## Plotting results

After having run `run_all.py`, all necessary results are computed.
You can plot the results using the files in the `notebooks` folder:
- `01_plot_fc_measure_comparison.ipynb`: comparison of the FC measures,
- `02_plot_clustering.ipynb`: results of the hierarchical clustering,
- `03_plot_dataset_comparison.ipynb`, for a comparison between datasets.


## Contact

In case of questions, suggestions, problems etc. please send an email to isi.lehmann@maastrichtuniversity.nl or helena.puentediaz@maastrichtuniversity.nl, or open an issue here on Github.

## Citing

If you use this code in an academic paper, please cite [1]:

    @inproceedings{Lehmann2027,
      title={Zero-lag-sensitive sensor-space EEG functional connectivity measures better distinguish eyes-open and eyes-closed resting states in children},
      author={Lehmann, Isabell and Puente-Díaz, Helena and van den Berg, Robert and Hunyadi, Borbála},
      booktitle={submitted for review},
      year={2027}
      } 
    

[1] I. Lehmann, H. Puente-Díaz, R. van den Berg, and B. Hunyadi, **Zero-lag-sensitive sensor-space EEG functional connectivity measures better distinguish eyes-open and eyes-closed resting states in children**, *submitted for review*, 2027.
