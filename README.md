## About

This README provides a brief summary for the files in the repository regarding SCA on AES C implementation on Raspberry Pi. The attack was reported in WOOT'25.

## Copyright and license
Copyright (C) 2025, NTU

The databases, the models and the companion python scripts of this repository are placed under the BSD licence.
Please check the [LICENSE](LICENSE) file for more information.

## Content of the file

The main files are:
* `main_challenge.py`: to run the training and testing of the dataset
The default setting is using CNN model, and ID leakage model. For tuning the hyperparameters, random search is done for 100 iterations and best performing model will be selected.   
* `plot_challenge.py`: to plot the figures after the testing is done  
This will generate the GE plot for best model and for all 100 random models.
* `F_trace_raw.h5`: the dataset, comprises of: 1) "Profiling_traces" and 2) "Attack_traces"
Inside, there are two data: "traces" and "metadata". The "traces" is 2D dataset with 7,000 sample points There are 150,000 traces for training and 50,000 traces for testing.
The "metadata" will consist of "plaintext", "key", and "label". The "label" is the output of first round Sbox, given "plaintext" and "key".
More details about how to load the data, can be found in the dataloader.py inside the folder src.

The libraries used for running this code:
* The `h5py` HDF5 library ([http://www.h5py.org/](http://www.h5py.org/)).
* The `numpy` scientific computing library ([http://www.numpy.org/](http://www.numpy.org/)).
* The `matplotlib` plotting library ([https://matplotlib.org/](https://matplotlib.org/)).
* The `pytorch` library  ([https://pytorch.org/](https://pytorch.org/), the tests were conducted on version **1.9.0** for Linux).

The specification of the workstation we used for running the experiment:
* Intel(R) Xeon(R) W-2123 CPU @ 3.60GHz,
*  NVIDIA Quadro P6000 GPU,

The specification of the target device:
* Raspberry Pi 4B board with a Broadcom BCM2711 SoC. 
* Features a quad-core out-of-order ARM Cortex-A72 (ARMv8, 64-bit) processor, operating at a maximum frequency of 1.8 GHz. 
* Runs on the Bullseye version of the Raspberry Pi OS (Debian Linux). 

To run the code, first call [main_challenge.py](main_challenge.py). The index of the best model will be returned by the function.
