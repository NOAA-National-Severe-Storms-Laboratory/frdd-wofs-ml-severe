#======================================================
# This script uses the newer ML training classes in ml_trainer.py
# and stacking_classifier.py from /wofs_ml_severe/fit/ 
# and /wofs_ml_severe/common respectively to train the 
# ML Severe models.
# 
# Author: Lucas Jones (Git username : LucasJ-NSSL)
# Email: lucas.jones@noaa.gov
# Date: Sept. 28, 2026
#======================================================

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

sys.path.insert(0, '/home/lucas.jones/frdd-wofs-ml-severe')
sys.path.insert(0, '/home/lucas.jones/python_packages/frdd-wofs-post')

# necessary to prevent multiprocessing from infinitely looping as it spawns
if __name__ == "__main__":

    # Set "" ONLY in the parent process BEFORE importing MLTrainer.
    # This ensures that GPU VRAM is not held by the parent process unnecessarily.
    # Spawned child processes skip this block and keep the "0" or "" set by train_model().
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    from wofs_ml_severe.fit.ml_trainer import MLTrainer   

    print("============= STARTING A NEW TRAINING PIPELINE ============='")

    targets = ['severe_mesh', 'severe_wind', 'severe_torn', 'any_severe', 'any_sig_severe']     #'sig_severe_hail',  'severe_hail'
            #'sig_severe_wind', , 'severe_warn', 'torn_warn', "hail_size"
            #'hail', 'wind', 'mesh', 'tornado_probsevere']

    lead_times = ['first_hour', 'second_hour', 'third_hour', 'fourth_hour']    #
    
    # specify individual models. If None, the default models based on hazard type are used below
    models = ["NNClassifier", "XGBClassifier", "RFClassifier", "LogisticRegression"]      # "XGBRegressor", "BaselineLR", "NNRegressor" , "RFRegressor"
    VERSION = "final"          # the file_log or versioning information to add at the end of the model filename
    OVERWRITE = True              # whether or not to overwrite the existing models of the same configuration

    custom_kws = {
    'data_path' : '/work2/lucas.jones/WoFS-ML-Severe/ml_data/',
    'return_full_dataframe': False, 
    'random_state' : 123, 
    'months' : ['April', 'May', 'June'],
    'years' : [2026],  
    'mode' : 'training', 
    'version': "eqhazRM"}

    # train the models
    for target in targets:

        if target == "hail_size" or target == "mesh" and models is None:
            models = ["XGBRegressor", "RFRegressor", "NNRegressor"]
        elif models is None:
            models = ["NNClassifier", "XGBClassifier", "RFClassifier", "LogisticRegression"]  
            
        for model in models:
            for time in lead_times:
                # default to performing calibration (if a regression model MLTrainer automatically 
                # changes to false), hyperparameter tuning, no ensemble calibration (not all the 
                # models have been trained yet)
                trainer = MLTrainer(calibrate = True, hyopt_tune = True, ensemble_calibration = True,
                                    overwrite = OVERWRITE, debug = False, file_log = VERSION, 
                                    outpath = "/work2/lucas.jones/WoFS-ML-Severe/ml_models/",
                                    loader_kws = custom_kws)
                trainer.train_model(model, target, time)

    print("===================== Training Complete ======================")
