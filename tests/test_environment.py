import os
os.environ['TF_USE_LEGACY_KERAS'] = '0'
import logging
import unittest
from pathlib import Path
import sys
from unittest import mock

# > Third-party dependencies
import tensorflow as tf


class TestMixedPrecisionSupport(unittest.TestCase):
    """
    Test the GPU mixed precision detection in setup.environment.

    Test coverage:
    1. `test_nvidia_modern_gpu`: compute capability >= 7 is supported.
    2. `test_nvidia_old_gpu`: compute capability < 7 is not supported.
    3. `test_apple_metal_gpu`: Apple GPUs (tensorflow-metal) report no compute
       capability, only {'device_name': 'METAL'}, and are supported.
    4. `test_unknown_device`: devices without either are not supported.
    5. `test_initialize_strategy_metal`: initialize_strategy enables
       mixed_float16 on a Metal GPU instead of raising a KeyError.
    6. `test_initialize_strategy_old_nvidia`: initialize_strategy keeps
       float32 on an old NVIDIA GPU.
    """

    @classmethod
    def setUpClass(cls):
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(message)s",
            datefmt="%d/%m/%Y %H:%M:%S",
            level=logging.ERROR
        )

        current_file_dir = Path(__file__).resolve().parent
        if current_file_dir.name == "tests":
            project_root = current_file_dir.parent
        else:
            project_root = current_file_dir
        sys.path.append(str(project_root / 'src'))

        from setup import environment
        cls.environment = environment

    def setUp(self):
        self.device = tf.config.PhysicalDevice(
            name='/physical_device:GPU:0', device_type='GPU')

    def tearDown(self):
        tf.keras.mixed_precision.set_global_policy('float32')

    def _patch_details(self, details):
        return mock.patch.object(
            self.environment.tf.config.experimental, 'get_device_details',
            return_value=details)

    def test_nvidia_modern_gpu(self):
        with self._patch_details({'compute_capability': (8, 6),
                                  'device_name': 'NVIDIA RTX A6000'}):
            self.assertTrue(
                self.environment.device_supports_mixed_precision(self.device))

    def test_nvidia_old_gpu(self):
        with self._patch_details({'compute_capability': (6, 1),
                                  'device_name': 'NVIDIA GTX 1080'}):
            self.assertFalse(
                self.environment.device_supports_mixed_precision(self.device))

    def test_apple_metal_gpu(self):
        with self._patch_details({'device_name': 'METAL'}):
            self.assertTrue(
                self.environment.device_supports_mixed_precision(self.device))

    def test_unknown_device(self):
        with self._patch_details({}):
            self.assertFalse(
                self.environment.device_supports_mixed_precision(self.device))

    def test_initialize_strategy_metal(self):
        with self._patch_details({'device_name': 'METAL'}):
            self.environment.initialize_strategy(
                use_float32=False, active_gpus=[self.device])
        self.assertEqual(
            tf.keras.mixed_precision.global_policy().name, 'mixed_float16')

    def test_initialize_strategy_old_nvidia(self):
        with self._patch_details({'compute_capability': (6, 1)}):
            self.environment.initialize_strategy(
                use_float32=False, active_gpus=[self.device])
        self.assertEqual(
            tf.keras.mixed_precision.global_policy().name, 'float32')


if __name__ == '__main__':
    unittest.main()
