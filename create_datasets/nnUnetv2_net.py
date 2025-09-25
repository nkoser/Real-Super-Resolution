import os
import tempfile
from os.path import basename
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
from batchgenerators.utilities.file_and_folder_operations import join
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
from tqdm import tqdm

from config import Config


class nnUnetV2Predictor:

    def __init__(self, config: Config, device: torch.device) -> None:

        """
        Initialize the nnUnetV2Predictor with configuration and device.
        :param config: Configuration object containing settings.
        :param device: Torch device to run the model on.
        """
        # super().__init__(*args, **kwargs)

        self.config = config
        self.device = device
        self.__set_paths(self.config.env_paths.nnUnet_results)
        self.nnUNet_results = os.environ.get('nnUNet_results')
        self.predictor = nnUNetPredictor(**self.config.predictor.params._to_dict(), device=self.device)
        self.__init_model_from_folder()

    def __init_model_from_folder(self):
        """
        Initialize the model from a trained model folder.
        :return: None
        """
        self.predictor.initialize_from_trained_model_folder(
            join(self.nnUNet_results, self.config.model.model_training_output_dir),
            use_folds=tuple(self.config.model.use_folds),
            checkpoint_name=self.config.model.checkpoint_name,
        )

    def __set_paths(self, results_path: str) -> None:
        """
        Set environment paths for nnUNet.
        :param results_path: Path to store results.
        :return: None
        """
        dummy_dir = Path(tempfile.mkdtemp())

        os.environ.update({
            'nnUNet_raw': str(dummy_dir / "raw"),
            'nnUNet_preprocessed': str(dummy_dir / "preprocessed"),
            'nnUNet_results': results_path
        })

    def load_nifti(self, path) -> tuple:
        io = SimpleITKIO()
        data, properties = io.read_images([path])
        return data, properties

    def __create_list_of_input_arrays_and_properties(self, list_of_paths):
        ls_of_input_arr = []
        ls_input_props = []
        for p in tqdm(list_of_paths[:3], desc="Loading Nifti files"):
            a, props = self.__load_nifti(p)
            ls_of_input_arr.append(a)
            ls_input_props.append(props)
        return ls_of_input_arr, ls_input_props

    def __iterator(self, ls_of_input_arr, ls_input_probs):
        preprocessor = self.predictor.configuration_manager.preprocessor_class(verbose=self.predictor.verbose)
        for a, p in zip(ls_of_input_arr, ls_input_probs):
            data, seg, p = preprocessor.run_case_npy(a,
                                                     None,
                                                     p,
                                                     self.predictor.plans_manager,
                                                     self.predictor.configuration_manager,
                                                     self.predictor.dataset_json)
            yield {'data': torch.from_numpy(data).contiguous().pin_memory(), 'data_properties': p, 'ofile': None}

    def __predict_from_folder(self, list_of_paths):
        ls_of_input_arr, ls_input_props = self.__create_list_of_input_arrays_and_properties(list_of_paths)

        res_dict = self.predictor.predict_from_data_iterator(
            self.__iterator(ls_of_input_arr, ls_input_props),
            save_probabilities=False, num_processes_segmentation_export=3)

        return res_dict

    def predict_from_array(self, array, properties):
        seg = self.predictor.predict_single_npy_array(
            input_image=array,
            image_properties=properties,
            segmentation_previous_stage=None,
            output_file_truncated=None,
            save_or_return_probabilities=False,
        )
        return seg

    def predict_from_folder(self, list_of_paths: list[str], list_of_save_paths: list[str]) -> None:
        io = SimpleITKIO()

        def process_file(args):
            file, path = args
            input_arr, input_props = self.load_nifti(file)
            pred = self.predict_from_array(input_arr, input_props)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            io.write_seg(pred, path, input_props)
            print('Saved prediction to:', path)

        with ThreadPoolExecutor(max_workers=1) as executor:
            list(executor.map(process_file, tqdm(zip(list_of_paths, list_of_save_paths),
                                                 desc="Predicting from folder")))
