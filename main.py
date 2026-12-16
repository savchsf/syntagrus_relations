from glob import glob


import json

from conllu import *

from syntagrusbin import *
from scalers import *
from prepare_sets import *
from models import *

import argparse

def main(config_path):

    config=config_path
    if not config:
        config=input(".json setup config path: ")

    with open(config,encoding='utf-8') as f:
        config=json.load(f)

    exp_d=config["exp_dir"]

    #1. parse
    if "1" in config["stages"]:
        print("1. Parsing conllu...")
        dataset=ConlluDataset(config["unk_token"])
        dataset.compute(config["dataset_path"])
        datas=ConlluDataset.split_into_chunks(dataset,config['max_sentences'],exp_d+'/'+config["datasets_subdir"])
        dataset=ConlluDataset(config["unk_token"])
        dataset.compute(config["val_dataset_path"])
        datas_val=ConlluDataset.split_into_chunks(dataset,config['max_sentences'],exp_d+'/'+config["datasets_subdir_val"])
        print('Conllu parsed!')

    #2. Binarize
    if "2" in config["stages"]:
        print("2. Binarizing...")
        bin_=SynTagRusBinarizer(use_bert=config["use_bert"],bert_name=config["bert_name"], batch_size= config["batch_size"],
                                unk_token= config["unk_token"], use_head= config["use_head"], predict_head = config["predict_head"],
                                use_pos= config["use_pos"], use_morph= config["use_morph"], use_sentenceemb= config["use_sentenceemb"],
                                use_s_no= config["use_s_no"], use_distance= config["use_distance"], binary= config["binary"], sentence_batch= config["batch_sentence"]

                                )
        DatasetSplit.make_multiple_datasets(dataset_configuration=bin_,n=config["n_predictors"], export_path=exp_d+'/'+config['binarized_subdir'], chunks_dir=exp_d+'/'+config['datasets_subdir'],ignored=config['ignored'],strip_colon=config['strip_colon'],
                                            val_chunks=exp_d+'/'+config['datasets_subdir_val'],export_val=exp_d+'/'+config['binarized_subdir_val']
                                            )
        print('Binarized!')

    #3. Balance
    if "3" in config["stages"]:
        print("3. Balancing...")

        scaler=config["scaler"]
        match(scaler):
            case "MinMaxScaler":
                scaler=MinMaxScaler()
            case "StandardScaler":
                scaler=StandardScaler()
            case _:
                raise ValueError("Select a valid scaler")


        DatasetBalance.process_all(exp_d+'/'+config['binarized_subdir'], exp_d+'/'+config['balanced_subdir'], scaler=scaler, test_size=config["test_size"], k=config["k"], balance=config["methods"],h_balance=config["head_methods"],data_path_val=exp_d+'/'+config['binarized_subdir_val'])
        print("Balanced!")

    if "4" in config["stages"]:
        print("4. Training...")
        TrainModels.process_all(exp_d+'/'+config['balanced_subdir'],config["model"],exp_d+'/'+config['models_subdir'],thr=config['zero_threshold'],zero_weight=config['zero_weight'],zero_weight_h=config['zero_weight_h'])
        print('Trained!')


if __name__=="__main__":
    parser=argparse.ArgumentParser(description='Train model')
    parser.add_argument('-c','--config', type=str, default=None, help='Model training config')
    args=parser.parse_args()
    main(args.config)
