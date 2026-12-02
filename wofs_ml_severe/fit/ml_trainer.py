
from os.path import join, exists
import os
import itertools
import multiprocessing as mp 
from datetime import datetime
import traceback
import gc

# The custom classifier 
import sys
sys.path.insert(0, '/home/lucas.jones/frdd-wofs-ml-severe')
sys.path.insert(0, '/home/lucas.jones/python_packages/frdd-ml-workflow')
sys.path.insert(0, '/home/lucas.jones/python_packages/frdd-wofs-post')

from ..common.emailer import Emailer 
from ..io.io import MLDataLoader, HailSizeLoader
#from .ml_configuration import MLConfiguration
from ml_workflow import TunedEstimator 

from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
import numpy as np


class MLTrainer:
    """
    This class trains a variety of ML models for different hazards, lead times, and target
    variables for the ML Severe post processing tool. Baselines using certain baseline variables
    are also trained using logist regression. 

    Parameters
    -------------------
    outpath : str (default is '/work2/lucas.jones/ml_models/')
        The location where the trained ML models are saved.

    calibrate : bool (default is False)
        Controls whether the final classification models are calibrated using isotonic
        regression.

    hyopt_tune : bool (default is False)
        Controls whether hyperparameter tuning is performed for the ML models. 

    ensemble_calibration : bool (default is False)
        Controls whether the final classification model calibration is performed using an 
        ensemble mean of calibration classifiers fit to each fold of the cross validation.

    scaler : str (default is "standard")
        Determines the scaler used in the preprocessing pipeline.

    overwrite : bool (default is False)
        Whether to retrain and then overwrite previously trained models.

    debug : bool (default is False)
        Whether to train on a small subset of the data for testing purposes.

    file_log : str (default is None)
        A string to include at the end of the filename for the trained ML model. This can 
        help differentiate different training configurations.

    scorer : str (default is None)
        The scoring metric used for hyperparameter optimization. The default is average precision 
        for classification models, negative RMSE for regression models, or the scoring metric 
        specified in the configuration file that is fetched for that model. Otherwise, the user may
        specify a desired scoring metric.

    hyperopt_optimizer : str (default is None)
        The hyperparameter optimizer to use. The default is grid search for models with a small search
        space and TPE for model with a large search space. The user can specify a different optimizer.

    loader_kws : dict (default is None)
        A dictionary of keyword arguments used by the data loader.

    Attributes
    ---------------
    
    """
    
    BASELINE_VARS = ['uh_2to5_instant__time_max__amp_ens_mean_spatial_perc_90',
           'ws_80__time_max__amp_ens_mean_spatial_perc_90',
           #'hailcast__time_max__amp_ens_mean_spatial_perc_90',
          ]
    
    BASELINE_NMEP_VARS = [#'hail_nmep_>1.0_0km__prob_max',
                     'wind_nmep_>40_0km__prob_max',
                     'uh_nmep_>180_0km__prob_max',
                            ]
    
    OBJECT_FEATURES = ['area','eccentricity', 'extent', 'orientation',
                       'minor_axis_length', 'major_axis_length', 'ens_track_prob',
                       'area_ratio']

    # Since logistic regression has a small search space, we can use simple GridSearchCV
    # for the hyperparameter search. 
    SMALL_SEARCH_SPACES = [ "LogisticRegression", "BaselineLR", "LinearRegression", 'ElasticNet']
    
    REGRESSION_MODELS = ['ElasticNet', 'XGBRegressor', 'RFRegressor', 'NNRegressor', 
                        'ExplainableBoostingRegressor']
    
    CLASS_MODELS = ['LogisticRegression', 'BaselineClass',  'XGBClassifier', 'NNClassifier', 
                   'ExplainableBoostingClassifier', 'RFClassifier', 'BaselineLR']
    
    IS_KERAS_MODEL = ['NNRegressor', 'NNClassifier']
    
    
    def __init__(self, outpath='/work2/lucas.jones/WoFS-ML-Severe/ml_models/', 
                 calibrate=False, hyopt_tune=False, ensemble_calibration=False, 
                 scaler='standard',  overwrite=False, 
                 debug=False, file_log=None, scorer=None, hyperopt_optimizer=None,
                 loader_kws = None):
                 
    
        self.outpath = outpath
        self.calibrate = calibrate
        self.hyopt_tune = hyopt_tune 
        self.ensemble_calibration = ensemble_calibration 
        self.scaler = scaler 
        self.loader_kws = loader_kws
        self.debug = debug
        self.file_log = file_log 
        self.hyperopt_optimizer = hyperopt_optimizer
        if loader_kws is None:
            self.loader_kws = {'data_path' :  '/work2/lucas.jones/WoFS-ML-Severe/ml_data/', 
                               'return_full_dataframe': False, 'random_state' : 123, 
                               'months' : ['April', 'May', 'June'], 'years' : [2026],  
                               'mode' : 'training'}
        else:
            self.loader_kws = loader_kws
                
        self.overwrite = overwrite
        self.scorer = scorer
        self.emailer = Emailer()
        
    def train_model(self, model_name, target, lead_time, sample_weight=False):
        """Train the ML pipeline"""

        # The multiprocessing is neccesary to free up the GPU space
        # when training the XGBoost and NeuralNetwork models.
        self.uses_gpu = self.is_keras_model(model_name) or ('XGB' in model_name)

        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if self.uses_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
            os.environ["OMP_NUM_THREADS"] = "8"
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            os.environ["OMP_NUM_THREADS"] = "1"

        # Use "spawn" to prevent OpenMP and CUDA from deadlocking memory
        ctx = mp.get_context("spawn")

        fitting_process = ctx.Process(target = self.fitting, 
                                      args = (model_name, target, lead_time, sample_weight))
        fitting_process.start()
        fitting_process.join()

        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    def fitting(self, model_name, target, lead_time, sample_weight=False):
        
        self.is_keras = self.is_keras_model(model_name)
        
        '''
        self.is_xgb = "XGB" in model_name
        self.uses_gpu = self.is_keras or self.is_xgb

        # restrict GPU usage to neural networks and XGBoost, otherwise force CPU.
        if self.uses_gpu:

            os.environ["CUDA_VISIBLE_DEVICES"] = "0"

            # Crucial: ml_configuration.py imports tensorflow at top-level even for XGBoost!
            # Enabling memory_growth prevents TF from hogging all VRAM during XGBoost runs.
            try:
                import tensorflow as tf
                for gpu in tf.config.list_physical_devices('GPU'):
                    tf.config.experimental.set_memory_growth(gpu, True)
            except ImportError:
                pass
        else:
            # hide GPUs for random forest and logistic regression
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"'''

        # local import ensures tensorflow only initilizes inside the child process
        # spawned. This ensures the GPU is available to the child process.
        sys.path.insert(0, '/home/lucas.jones/frdd-wofs-ml-severe')
        from .ml_configuration import MLConfiguration

        self.sample_weight = sample_weight
        self.target_type = self.get_target_type(model_name)
        
        if self.target_type == 'regression' and self.calibrate:
            self.calibrate = False 
            print('Setting calibrate=False as it can only be applied to Classification Models')

        start_time = self.emailer.get_start_time()

        # Build a file path for the ML model and the hyperopt results. 
        ml_fname = self.get_filename(self.outpath, model_name, target, lead_time, ext='joblib')
        subject = self.get_email_subject(model_name, target, lead_time, ml_fname)
        hyp_path = join(self.outpath, 'hyperopt_results')
        hyp_fname = self.get_filename(hyp_path, model_name, target, lead_time, ext='json')
        
        if not self.overwrite and exists(ml_fname):
            return None
            
        # Get the configuration params for the ML models.
        config = MLConfiguration.get_config(model_name)

        # if no scorer is provided, get the scorer from ML Configuration
        if self.scorer is None:
            scorer = MLConfiguration.get_scorer(self.target_type)
        else:
            scorer = self.scorer
        
        # Load the ML Data.
        X, y, metadata = self.load_data(model_name, target, lead_time)

        # Get the CV params 
        cv, groups = self.get_cv_params(X,y,metadata)

        # Get HPO, pipeline, and calibration params
        hyperopt_kwargs = self.get_hyperopt_kws(model_name, cv, config, hyp_fname, scorer)
        pipeline_kwargs = self.get_pipeline_kws()
        calibration_cv_kwargs = self.get_calibration_kws(cv, config)

        if self.sample_weight:
            sample_weight = self.get_sample_weight(y)
        else:
            sample_weight = None

        result = self.fit_and_save(X, y, groups, sample_weight, config, hyperopt_kwargs, 
                            pipeline_kwargs, calibration_cv_kwargs, ml_fname)

        if result:
            try:
                self.emailer.send_email(subject, start_time)
            except:
                print('Unable to send email. Possibly an NSSL network issue.')

    def get_sample_weight(self, y, threshold=0):
        return np.where(y > threshold, 5, 1)
    
    def is_keras_model(self, model_name):
        return model_name in self.IS_KERAS_MODEL
    
    def get_target_type(self, model_name):
        
        if model_name  in self.CLASS_MODELS:
            return 'classification'
        
        elif model_name in self.REGRESSION_MODELS:
            return 'regression'
        
        else:
            raise ValueError(f'{model_name} is not in CLASS_MODELS or REGRESSION_MODELS!')
    
    def get_email_subject(self, model_name, target, lead_time, fname):
        """Get the message for the email"""
        print('\nTraining a new model....')
        subject = f"""Target: {target} 
          Model Name : {model_name} 
          Lead Time: {lead_time}
          File : {fname}
          \n"""
        print(subject)
        return subject
    
    def get_filename(self, path, model_name, target, lead_times, ext='joblib'):
        """Create the save name for the ML model."""
        # ISO 8601 timestamp format, safe for filenames
        #timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Replace spaces or other unsafe characters in model name and target variable
        model_name_safe = model_name.replace(' ', '_')

        if isinstance(target, list):
            target_safe = '_'.join(str(t) for t in target)
        else:
            target_safe = target.replace(' ', '_')
        
        # Convert lead times list to a string, joined by underscores
        if isinstance(lead_times, list):
            lead_times_str = '_'.join(str(lead_time) for lead_time in lead_times)
        else:
            lead_times_str = str(lead_times)
        
        # Construct the filename
        rs = self.loader_kws['random_state']
        
        filename = f"{model_name_safe}_{target_safe}_{lead_times_str}_rs_{rs}.{ext}"
        
        if self.file_log is not None:
            filename = filename.replace(f'.{ext}', f'_{self.file_log}.{ext}')
        
        return join(path, filename)
    
    
    def fit_and_save(self, X, y, groups, sample_weight, config, 
                     hyperopt_kwargs, pipeline_kwargs, calibration_cv_kwargs, fname):
        # Fit the model and save it.
        try: 
            model = config['model'](**config.get('model_params', {}))
            estimator = TunedEstimator(model, 
                                       pipeline_kwargs, hyperopt_kwargs, calibration_cv_kwargs)
            if hasattr(y, 'values'):
                y = y.values
        
            estimator.fit(X,y,groups,sample_weight)
            estimator.save(fname, keras=self.is_keras)
        except Exception as e:
            print(f'Model Training Error {traceback.format_exc()}')
            return False
    
        
        del estimator, X, y
        
        gc.collect()

        # in the case of a keras model, import tensorflow and clear the session to free
        # up the GPU
        if self.is_keras:
            try:
                import tensorflow as tf
                tf.keras.backend.clear_session()
            except ImportError:
                pass

        return True
    
    def load_data(self, model_name, target, time):
        """Load the input ML dataframe, target variable, and metadata"""
        self.loader_kws['target_column'] = target
        self.loader_kws['lead_time'] = time 

        if target == "hail_size":
            loader = HailSizeLoader(**self.loader_kws)
        else:
            loader = MLDataLoader(**self.loader_kws) 
        
        X, y, metadata = loader.load()
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
    
        if model_name == 'BaselineLR':
            # Reduced to 3 variables (hail, wind, UH). 
            X = self.get_baseline_features(X)
            bl_loader_kws = self.loader_kws.copy()
            
            bl_loader_kws['load_baseline_dataframe'] = True
            bl_loader = MLDataLoader(**bl_loader_kws) 
            
            X_bl, y_bl, metadata_bl = bl_loader.load() 
            
            # Add on the baseline variables. 
            X[self.BASELINE_VARS] = X_bl[self.BASELINE_VARS]         #BASELINE_NMEPVARS] = X_bl[self.BASELINE_NMEP_VARS]
        
        if self.debug:
            inds = np.random.choice(len(X), size=20000)
        
            X = X.iloc[inds]
            y = y[inds]
            metadata = metadata.iloc[inds]
    
            X.reset_index(inplace=True, drop=True)
            metadata.reset_index(inplace=True, drop=True)
    
        return X, y, metadata

    def get_calibration_kws(self, cv, config):
        """Initialize the kwargs for the calibration model.""" 
        calibration_cv_kwargs = None
        if self.calibrate:

            # force n_jobs = 1 for keras models to prevent CalibratedClassifierCV and hyperopt 
            # from spawning multiple processes that can deadlock GPU memory.
            cal_n_jobs = 1 if self.uses_gpu else config['n_jobs']

            calibration_cv_kwargs = {'method' : 'isotonic', 
                                     'ensemble' : self.ensemble_calibration, 
                                     'cv' : cv, 
                                     'n_jobs': cal_n_jobs}
        return calibration_cv_kwargs
        
    def get_pipeline_kws(self):
        """Get the pipeline kwargs"""
        # Initialize the kwargs for the Pipeline. 
        pipeline_kwargs={'imputer' : 'simple', 
                     'resample': None, 
                     'scaler': self.scaler,  
                        }
        #             'numeric_features' : numeric_features, 
        #             'categorical_features' :  categorical_features}
        
        return pipeline_kwargs
        
    
    def get_hyperopt_kws(self, model_name, cv, config, output_fname, backup_scorer):
        """Initialize the kwargs for the hyperparameter optimization"""
        if self.hyperopt_optimizer is None:
            optimizer = 'grid_search' if model_name in self.SMALL_SEARCH_SPACES else 'tpe'
        else:
            optimizer = self.hyperopt_optimizer
        
        if model_name in self.SMALL_SEARCH_SPACES or optimizer in ['grid_search', 'random_search']:
            if self.scorer is None:
                scorer = 'average_precision' if self.target_type=='classification' else 'neg_root_mean_squared_error'
            else:
                scorer = self.scorer
        else:
            scorer = backup_scorer

        hyperopt_kwargs = None
        if self.hyopt_tune:    

            # force n_jobs = 1 for keras models to prevent CalibratedClassifierCV and hyperopt 
            # from spawning multiple processes that can deadlock GPU memory.
            hpo_n_jobs = 1 if self.uses_gpu else config['n_jobs']

            hyperopt_kwargs = {'search_space' : config['search_space'], 
                               'optimizer' : optimizer, 
                               'max_evals' : config['n_iter'], 
                               'patience' : config['patience'], 
                               'scorer' : scorer, 
                               'n_jobs' : hpo_n_jobs, 
                               'cv' : cv, 
                               'output_fname' : output_fname}
            
        return hyperopt_kwargs
        
    def get_cv_params(self, X,y, metadata):
        """Get the Cross-validation parameters"""
        dates = metadata['Run Date']
        
        # Determine the example grouping for the cross-validation. 
        groups = self.dates_to_groups(dates, n_splits=5)
        
        # Initialize the cross-validation groups based on modeling task
        if self.target_type == "regression":
            cv = list(GroupKFold(n_splits=5).split(X, y, groups))
        else:
            cv = list(StratifiedGroupKFold(n_splits=5).split(X,y,groups))
        
        return cv, groups
        
    def dates_to_groups(self, dates, n_splits=5): 
        """Separated different dates into a set of groups based on n_splits"""
        df = dates.copy()
        df = df.to_frame()
    
        unique_dates = np.unique(dates.values)
    
        rs = np.random.RandomState(42)
        rs.shuffle(unique_dates)

        df['groups'] = np.zeros(len(dates))
        for i, group in enumerate(np.array_split(unique_dates, n_splits)):
            df.loc[dates.isin(group), 'groups'] = i+1 
        
        groups = df.groups.values
    
        return groups
    
  

    def get_baseline_features(self, X):
        """For the baseline method, using a logistic regression model
          trained on mid-level UH, 80-m wind speed, and hailcast.""" 
        return X[self.BASELINE_VARS]
