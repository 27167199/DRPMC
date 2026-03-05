# DRPMC

# Requirements

* python == 3.9
* pytorch == 12.8.0
* numpy == 1.26.3
* scikit-learn == 1.6.1
* pandas == 2.3.3
* rdkit == 2025.9.2
* scipy == 1.13.1
* yacs=0.1.8

# Files:

1.data

**geo_expression.csv**: Gene expression data for cancer cell lines.

**geo_mutation.csv**: Genomic mutation data for cancer cell lines.

**geo_methylation.csv**: DNA methylation data for cancer cell lines.

**pathway.csv**: Pathway enrichment scores for cance cell lines.

**ECFP.pkl**: Extended Connectivity Fingerprint for drugs.

**ESPF.pkl**: Explainable Substructure Partition Fingerprint for drugs.

**PSFP.pkl**: PubChem Substructure Fingerprint for drugs.

**GDSC2_ic50.csv**: The IC50 values matrix between 169 drugs and 536 cells.

**cell_line_info.csv**:  Specific information of Cancer cell lines.

**drug_info.csv**: Specific information of drugs.


2.pre_process

**drug_fingerprint.py**：The function is used for fingerprint feature extraction.

**main.py**: This function is used to train and test DRPMC.

**config.py**: This function is used to control the hyperparameters of DRPMC.

**data_load.py**: This function is used to load the data of cancer cell lines, drugs and IC50 values.

**data_process.py**: This function is used to process input data.

**model.py**: This function contains the DRPMC model components.

**utils.py**: This function contains the necessary processing subroutines.

## Usage

- How to run:python main.py

## Contact

If you have any questions or comments, please feel free to email Cheng Yan([yancheng01@hnucm.edu.cn](mailto:yancheng01@hnucm.edu.cn)).