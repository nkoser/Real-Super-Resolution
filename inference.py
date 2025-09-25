from config import Config
from inference.inference_mod import RealESRGANInference, SRGANInference, ResShiftInference, LDMInference


# from inference.inference_pipeline import RealESRGANInference, SRGANInference, ResShiftInference, LDMInference


def main():
    config_path = 'config/inference/config_inference_resshift.yaml'
    config = Config.from_yaml(config_path)

    if config.model_name == 'Real-ESRGAN':
        inference = RealESRGANInference(config_path)
    elif config.model_name == 'SRGAN':
        inference = SRGANInference(config_path)
    elif config.model_name == 'ResShift':
        inference = ResShiftInference(config_path)
    elif config.model_name == 'LDM':
        inference = LDMInference(config_path)
    else:
        raise ValueError(f"Unknown model name: {config.model_name}")

    inference.run_inference()


if __name__ == '__main__':
    main()
