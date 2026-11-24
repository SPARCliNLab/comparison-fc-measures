# Comparison of power-based Functional Connectivity (FC) measures

This repository contains the code for computing FC as in [1] and comparing the different FC measures.

After downloading the repository, open it e.g. in VS Code.


## Computing FC measures

[to be explained]


## Alpha power correction

[to be explained]


## Plotting FC comparisons

Once FC is computed, you can compare the measures using the notebook `paper_plots.ipynb`.

You can specify the folder in which the the FC lies (`FC_results_folder`).
Notice that the folder is expected to have a subfolder "data", in which the FC is stored.
If that is not the case the your data, you can modify the `resfolder` in the next cell.

You can choose the `FC_measures`, `segment`, and `condition`.
Then, run the cells to generate the figures from the paper.

[add hierarchical clustering]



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

