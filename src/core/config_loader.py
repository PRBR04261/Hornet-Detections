import logging

import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)


def validate_required_keys(config: dict, required_keys: list) -> None:
    missing_keys = [key for key in required_keys if key not in config]
    if missing_keys:
        logging.error(
            f"Error: Missing required configuration keys: {', '.join(missing_keys)}"
        )
        raise KeyError(
            f"Error: Missing required configuration keys: {', '.join(missing_keys)}"
        )


import logging


def _raise_config_error(message: str) -> None:
    """Helper to log and raise a consistent validation error."""
    logging.error(message)
    raise ValueError(message)


def validate_value_types(config: dict) -> None:
    """Validate configuration dictionary parameter types and bounds."""
    # 1. Validate 'conf_threshold'
    conf_threshold = config.get("conf_threshold")
    if (
        not isinstance(conf_threshold, (int, float))
        or isinstance(conf_threshold, bool)
        or not 0 <= conf_threshold <= 1
    ):
        _raise_config_error("Error: 'conf_threshold' must be a number between 0 and 1")

    # 2. Validate 'capture_interval'
    capture_interval = config.get("capture_interval")
    if (
        not isinstance(capture_interval, (int, float))
        or isinstance(capture_interval, bool)
        or capture_interval <= 0
    ):
        _raise_config_error("Error: 'capture_interval' must be a positive number")

    # 3. Validate 'camera_type'
    if "camera_type" in config:
        allowed_cameras = ["pi", "arducam", "imx500"]
        if config["camera_type"] not in allowed_cameras:
            _raise_config_error(
                f"Error: 'camera_type' must be one of {allowed_cameras}"
            )

    # Resolve camera settings dictionary (handles root config or nested camera sub-dict)
    cam_config = (
        config.get("camera", {}) if isinstance(config.get("camera"), dict) else config
    )

    # 4. Validate 'autofocus_mode'
    if "autofocus_mode" in cam_config:
        if not isinstance(cam_config["autofocus_mode"], bool):
            _raise_config_error("Error: 'autofocus_mode' must be a boolean value")

    # 5. Validate 'lens_position'
    if "lens_position" in cam_config:
        lens_pos = cam_config["lens_position"]
        if (
            not isinstance(lens_pos, int)
            or isinstance(lens_pos, bool)
            or not (0 <= lens_pos <= 10)
        ):
            _raise_config_error(
                "Error: 'lens_position' must be an integer between 0 and 10"
            )

    # 6. Validate 'gain'
    if "gain" in cam_config:
        gain = cam_config["gain"]
        if not isinstance(gain, (int, float)) or isinstance(gain, bool) or gain < 0:
            _raise_config_error("Error: 'gain' must be a non-negative number")


def load_config(config_path="config/config.yaml") -> dict:
    """Load the configuration from the specified YAML file.

    Args:
        config_path (str): The path to the configuration file.

    Returns:
        dict: The loaded configuration.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If there is an error parsing the YAML file.
        KeyError: If any required configuration key is missing.
    """
    try:
        with open(config_path, "r") as file:
            config = yaml.safe_load(file)
    except FileNotFoundError as e:
        logging.error(f"Error: '{config_path}' file not found.")
        raise e
    except yaml.YAMLError as e:
        logging.error("Error: Failed to parse the YAML config file.")
        raise e

    # List of required configuration keys
    required_keys = [
        "model_path",
        "images_folder",
        "log_file_path",
        "conf_threshold",
        "class_names",
        "capture_interval",
    ]

    validate_required_keys(config, required_keys)
    validate_value_types(config)

    return config


if __name__ == "__main__":
    config = load_config()  # Load the config

    # Test the config
    logging.info("Configuration loaded successfully:")
    for key, value in config.items():
        logging.info(f"{key}: {value}")
