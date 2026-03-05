import pickle
import numpy as np
import pandas as pd


def dataload(**cfg):
    response = cfg['path']['response']
    mutation = cfg['path']['mutation']
    methylation = cfg['path']['methylation']
    gene = cfg['path']['gene']
    pathway_file = cfg['path']['pathway']
    morgan_file = cfg['path']['morgan']
    espf_file = cfg['path']['espf']
    psfp_file = cfg['path']['psfp']

    response = pd.read_csv(response, index_col=0)
    drug_key = response.columns.values
    pair = []
    for index, row in response.iterrows():
        for i in drug_key:
            if np.isnan(row[i]) == False:
                pair.append([index, i, row[i]])

    mut_feature = pd.read_csv(mutation, index_col=0)
    exp_feature = pd.read_csv(gene, index_col=0)
    methy_feature = pd.read_csv(methylation, index_col=0)
    pathway = pd.read_csv(pathway_file, index_col=0)

    with open(morgan_file, 'rb') as f:
        morgan_fp = pickle.load(f)
    with open(espf_file, 'rb') as f:
        espf_fp = pickle.load(f)
    with open(psfp_file, 'rb') as f:
        pubchem_fp = pickle.load(f)
    drug_feature = {}
    for i in drug_key:
        drug_feature[i] = [morgan_fp[int(i)], espf_fp[int(i)], pubchem_fp[int(i)]]
    return drug_feature, mut_feature, exp_feature, methy_feature, pathway, pair, response.index.values, response.columns.values