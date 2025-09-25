## Real Super-Resolution for Proximal Femur: Enhanced Computation of Structural Bone Metrics from Clinical CTs ([MICCAI 2025 Paper](https://papers.miccai.org/miccai-2025/paper/3144_paper.pdf), [MICCAI 2025 Poster](paper_assets/Superresolution_poster.pdf)) 🦴🖼️🔍
``` text
                   _ \                |       ___|                                  _ \                      |         |   _)               
                  |   |   _ \   _` |  |     \___ \   |   |  __ \    _ \   __|      |   |   _ \   __|   _ \   |  |   |  __|  |   _ \   __ \  
                  __ <    __/  (   |  |           |  |   |  |   |   __/  | _____|  __ <    __/ \__ \  (   |  |  |   |  |    |  (   |  |   | 
                 _| \_\ \___| \__,_| _|     _____/  \__,_|  .__/  \___| _|        _| \_\ \___| ____/ \___/  _| \__,_| \__| _| \___/  _|  _| 
                                                           _|                                                                               
```

## Description
This is the official repository for the paper "Real Super-Resolution for Proximal Femur: Enhanced Computation of Structural Bone Metrics from Clinical CTs" accepted at MICCAI 2025.


![paper_assets/Pipeline_overview.png](paper_assets/Pipeline_Overview.png)

## Authors

Niklas C. Koser_1*, Marten J. Finck_2∗, Felix N. von Brackel_3, Benjamin
Ondruschka_4, Sören Pirk_2, Claus-C. Glüer_1

1. i2Lab@Section Biomedical Imaging, Kiel University, University Hospital Schleswig-Holstein, Kiel 
2. Visual Computing and Artificial Intelligence, Kiel University, Kiel
3. Department of Osteology and Biomechanics, University Medical Center
Hamburg–Eppendorf, Hamburg
4. Institute of Legal Medicine, University Medical Center Hamburg-Eppendorf,
Hamburg

*These authors contributed equally to this work.

## Data
The data will be provided soon. 
If you have any further questions, please feel free to contact me: niklas.koser@rad.uni-kiel.de


### Workflow for Dataset Preparation

This guide describes the steps required to prepare the data for further processing.  
The process includes creating a bone mask, normalizing the datasets, and generating 2D or 2.5D datasets for model training.  
Each step is performed with a dedicated Python script, and all paths and parameters can be configured through YAML configuration files.  

---

### Step 1: Create the Bone Mask

The first step is to compute the bone mask for all patients.  
This is done using the following script:

```bash
python calculate_k_ct_bone_mask.py
```

The resulting bone mask is valid for both **clinical CTs** and **HRpQCTs**,  
since the two modalities are registered to each other.  

All paths and parameters for this step can be configured in **`config_bone_mask.yaml`**.  

---

### Step 2: Generate Normalized Datasets

Once the bone mask is available, the next step is to generate normalized datasets.  
Run the following script:

```bash
python create_preprocessed_datasets.py
```

- **Clinical CTs:** Images are directly normalized to the range `[0,1]`.  
- **HRpQCTs:** Images are clipped first and then normalized to `[0,1]`.  

After normalization, the bone mask is applied to the images.  
This ensures that only the bone region is retained in the final dataset.  

You can configure the input/output paths and other options in **`config_preprocessed_dataset.yaml`**.  

---

### Step 3: Create 2D or 2.5D Datasets

Before training the models, the datasets need to be converted into a memory-efficient format.  
This is achieved with the following script:

```bash
python create_2d_or_2.5d_datasets.py
```

Here, you can choose whether to generate **2D datasets** or **2.5D datasets**, depending on your training setup.  
Creating these datasets in advance avoids memory bottlenecks during training.  

All relevant paths and settings are defined in **`config_2d_or_2.5d_dataset.yaml`**.  

---

✅ By following these three steps, you will obtain clean, normalized, and memory-optimized datasets,  
ready to be used for training your models.  


## Models
You just can start training the models by calling the train*.py scripts. 
Each Model you can configure in the respective config*.yaml file under config/train folder.

## Pretrained Models
We provide pretrained models for the following architectures:
- SRGAN (2D & 2.5D)
- LDM (2D & 2.5D)
- ResShift (2D & 2.5D)
- Real-ESRGAN (2D & 2.5D)

You can download the models from [Weights](https://cloud.rz.uni-kiel.de/index.php/s/TFxJpz9RxAZEXTr).

## Inference
For the inference you can use the respective inference*.py scripts and specify the model you want to use in the respective config*.yaml file under config/inference folder.


## Evaluation
Since the dataset splitting is based on the bone metrics of the HR-CTs it is necessary to first compute these metrics. This involves template matching, center point computation, ROI extraction, bone metrics calculation, and finally, the creation of the dataset splits. Run these sub-processes by calling 
```python
evaluation = Evaluation("config/eval/evaluation.yaml")
evaluation.dataset_splits()
```
in the evaluate.py script.
To evaluate the LR-CTs or one of the experiments, run the following command within the same script:
```python
# LR Evaluation
evaluation.evaluate_experiment("baseline_lr")
# SR Evaluation for the Experiments
evaluation.evaluate_experiment("experiment_folder_name")
```
Hint: Set the directory paths within the config file.



## Visuals

![Super-Resolution/Super-Resolution.png](paper_assets/Super-Resolution.png)

## Results

# Mean, standard deviation and Pearson correlation coefficient (r) of the bone microstructure metrics  

*Tb.Th and Tb.Sp are in mm, Tb.N in mm⁻¹.*

| Metric        | LR                | SRGAN 2D          | SRGAN 2.5D       | Real-<br>ESRGAN+ 2D | Real-<br>ESRGAN+ 2.5D | LDM 2D            | LDM 2.5D          | ResShift 2D       | ResShift 2.5D     | HR                |
|---------------|-------------------|-------------------|------------------|---------------------|-----------------------|-------------------|-------------------|-------------------|-------------------|-------------------|
| BV/TVₕ        | .15±.2<br>r=.5    | .54±.14<br>r=.35  | .46±.15<br>r=.42 | .43±.16<br>r=**.73** | .41±.14<br>r=.71      | .62±.07<br>r=.29  | .64±.08<br>r=.37  | .59±.10<br>r=.64  | .62±.10<br>r=**.73** | .56±.06           |
| Tb.Thₕ        | .86±.53<br>r=.33  | .60±.08<br>r=.64  | .63±.10<br>r=.81 | .51±.12<br>r=.77    | .50±.10<br>r=.80      | .54±.06<br>r=.82  | .57±.07<br>r=.74  | .63±.11<br>r=**.86** | .63±.11<br>r=**.86** | .58±.08           |
| Tb.Spₕ        | 5.1±3.8<br>r=0    | .63±.15<br>r=.13  | .89±.49<br>r=-.08| .65±.14<br>r=.20    | .65±.12<br>r=**.33**  | .41±.06<br>r=-.22 | .41±.06<br>r=-.10 | .50±.09<br>r=-.06 | .47±.07<br>r=.07  | .64±.05           |
| Tb.Nₕ         | .21±.09<br>r=-.58 | .82±.09<br>r=.22  | .69±.15<br>r=-.15| .86±.06<br>r=.21    | .88±.05<br>r=.47      | 1.1±.07<br>r=.74  | 1.0±.06<br>r=**.79** | .89±.09<br>r=.67  | .92±.09<br>r=.62  | .82±.06           |
| BV/TVₙ        | .01±.01<br>r=.35  | .31±.20<br>r=-.03 | .25±.20<br>r=.21 | .05±.04<br>r=.82    | .06±.04<br>r=.77      | .10±.07<br>r=.64  | .12±.07<br>r=.83  | .06±.05<br>r=.81  | .06±.04<br>r=**.85** | .11±.10           |
| Tb.Thₙ        | .79±1.18<br>r=.95 | .46±.11<br>r=.85  | .46±.14<br>r=.92 | .40±.32<br>r=**.97** | .36±.20<br>r=**.97**  | .32±.21<br>r=**.97** | .34±.19<br>r=**.97** | .36±.27<br>r=**.97** | .35±.29<br>r=**.97** | .35±.14           |
| Tb.Spₙ        | 8.4±8.3<br>r=-.41 | .99±.53<br>r=-.28 | 1.4±.95<br>r=.39 | 2.8±1.9<br>r=.72    | 2.1±1.3<br>r=**.93**  | 1.3±.78<br>r=-.20 | 1.0±.19<br>r=.51  | 2.3±.83<br>r=.49  | 2.2±1.0<br>r=.74  | 3.5±6.0           |
| Tb.Nₙ         | .07±.07<br>r=.37  | .76±.24<br>r=-.27 | .66±.29<br>r=.13 | .41±.18<br>r=.68    | .49±.17<br>r=**.75**  | .72±.24<br>r=-.18 | .75±.13<br>r=.51  | .42±.15<br>r=.62  | .44±.16<br>r=.74  | .53±.25           |
| BV/TVₜ        | .00±.01<br>r=.27  | .27±.20<br>r=-.24 | .22±.19<br>r=.13 | .03±.04<br>r=**.76** | .04±.03<br>r=.63      | .05±.03<br>r=.08  | .05±.04<br>r=.19  | .02±.01<br>r=.06  | .02±.02<br>r=.71  | .11±.09           |
| Tb.Thₜ        | .22±.24<br>r=.26  | .40±.07<br>r=-.18 | .37±.06<br>r=.34 | .26±.04<br>r=**.83** | .27±.02<br>r=.75      | .22±.02<br>r=.15  | .23±.02<br>r=.58  | .22±.03<br>r=.79  | .21±.02<br>r=.79  | .30±.05           |
| Tb.Spₜ        | 6.9±8.3<br>r=-.19 | 1.0±.64<br>r=-.15 | 1.5±1.2<br>r=-.17| 3.1±2.2<br>r=**.83** | 1.9±.76<br>r=.60      | 1.3±.50<br>r=-.08 | 1.4±.41<br>r=-.21 | 2.8±1.0<br>r=.58  | 2.9±1.5<br>r=.48  | 1.6±.80           |
| Tb.Nₜ         | .05±.07<br>r=.26  | .78±.23<br>r=-.18 | .70±.30<br>r=-.04| .40±.20<br>r=**.66** | .51±.16<br>r=.60      | .72±.19<br>r=.01  | .66±.16<br>r=-.09 | .37±.12<br>r=.58  | .40±.19<br>r=.62  | .60±.18           |


## Support
If you have any question or something is not clear, 
please open an issue in the repository or contact me directly at: niklas.koser@rad.uni-kiel.de

## Roadmap
We will work further on this repository and rework the code to make it more user-friendly and easier to use.
In the near future we will extend all the models to 3D data and benefit from the MedVAE framework to train the models on 3D data.
If you have any suggestions or ideas for improvements, please open an issue in the repository or let me know directly at: niklas.koser@rad.uni-kiel.de


## Authors and acknowledgment
This project is based on SRGAN, LDM (Monai), BasicSR, Real-ESRGAN and ResShift. In (particular we) used the implementations from [SRGAN](https://github.com/Lornatang/SRGAN-PyTorch), 
[LDM](https://github.com/Project-MONAI/tutorials/tree/main/generation/3d_ldm), 
[BasicSR](https://github.com/XPixelGroup/BasicSR), 
[Real-ESRGAN](https://github.com/Lornatang/Real_ESRGAN-PyTorch), 
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), 
[ResShift](https://github.com/zsyOAOA/ResShift)
For every model we adopt it to our dataset and extended it to 2.5D. 
Thanks for their awesome works.

This work has been financially supported by the Federal Ministry of Education and Research, Germany (grant 01EC1908A). +
Furthermore, this work was supported by the IDIR-Project (Digital Implant Research), a cooperation financed
by Kiel University, University Hospital Schleswig-Holstein and Helmholtz Zentrum
Hereon.

## License
This project is licensed under Apache-2.0 License, S-Lab License and BSD 3-Clause License. 

## Project status
This project is currently in development. We are actively working on improving the models and extending them to 3D data.
