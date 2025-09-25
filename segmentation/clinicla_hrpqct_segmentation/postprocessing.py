import glob
import os
import SimpleITK as sitk
import pydicom

from os.path import join
from tqdm import tqdm

from config import Config
from utils import resample_volume


def main():

    config = Config.from_yaml('../segmentation_config/config_postprocessing.yaml')

    k_ct_seg = glob.glob(join(config.k_ct_seg_dir,'*.nii.gz'))
    k_ct_seg.sort()

    output = config.output_dir
    os.makedirs(output, exist_ok=True)

    k_cts = glob.glob(join(config.k_cts_dir,"*", "preprocessed_k_ct", '*'))
    k_cts.sort()


    for k_ct,k_ct_ in tqdm(zip(k_ct_seg,k_cts), desc="Processing files"):

        slices = glob.glob(join(k_ct_, '*.dcm'))
        arr_size = pydicom.dcmread(slices[0]).pixel_array.shape
        new_size = (arr_size[1], arr_size[0], len(slices))

        sitk_image = sitk.ReadImage(k_ct)
        sitk_seg = resample_volume(sitk_image, new_size= new_size,
                                   new_spacing=(0.082, 0.082, 0.082),
                                   interpolator=sitk.sitkNearestNeighbor)
        sitk_seg = sitk.SmoothingRecursiveGaussian(sitk_seg,
                                                   sigma=[1.0,1.0,1.0])
        sitk_seg = sitk.BinaryThreshold(sitk_seg, lowerThreshold=0.5, upperThreshold=300, insideValue=1, outsideValue=0)

        sitk.WriteImage(sitk_seg, join(output, os.path.basename(k_ct)[:4]+'-23_seg.nii.gz'))


if __name__ == "__main__":
    main()

