import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

from source import utils
from source.constants import Constants
from source.preprocessing.epoch import Epoch
from source.preprocessing.heart_rate.heart_rate_service import HeartRateService


class HeartRateFeatureService(object):
    WINDOW_SIZE = 10 * 30 - 15

    @staticmethod
    def load(subject_id):
        heart_rate_feature_path = HeartRateFeatureService.get_path(subject_id)
        feature = pd.read_csv(str(heart_rate_feature_path), delimiter=' ').values
        return feature

    @staticmethod
    def get_path(subject_id):
        return Constants.FEATURE_FILE_PATH.joinpath(subject_id + '_hr_feature.out')

    @staticmethod
    def get_path_mesa_protocol(subject_id):
        return Constants.FEATURE_FILE_PATH.joinpath("mesa", subject_id + '_hr_feature.out')

    @staticmethod
    def write(subject_id, feature):
        heart_rate_feature_path = HeartRateFeatureService.get_path(subject_id)
        np.savetxt(heart_rate_feature_path, feature, fmt='%f')

    @staticmethod
    def write_mesa_protocol(subject_id, feature):
        heart_rate_feature_path = HeartRateFeatureService.get_path_mesa_protocol(subject_id)
        np.savetxt(heart_rate_feature_path, feature, fmt='%f')

    @staticmethod
    def build(subject_id, valid_epochs):
        heart_rate_collection = HeartRateService.load_cropped(subject_id)
        return HeartRateFeatureService.build_hrv_features_from_collection(heart_rate_collection, valid_epochs)

    @staticmethod
    def build_mesa_protocol(subject_id, valid_epochs):
        heart_rate_collection = HeartRateService.load_cropped(subject_id)

        return HeartRateFeatureService.build_hrv_features_from_collection_mesa_protocol(heart_rate_collection, valid_epochs)

    @staticmethod
    def build_hrv_features_from_collection(heart_rate_collection, valid_epochs):
        heart_rate_features = []
        # TODO here we don't interpolate these signals
        # interpolated_timestamps, interpolated_hr = HeartRateFeatureService.interpolate_and_normalize(
        #     heart_rate_collection)
        interpolated_timestamps = heart_rate_collection.timestamps.flatten()
        interpolated_hr = heart_rate_collection.values.flatten()
        for epoch in valid_epochs:
            # TODO here we do not use 10 minutes
            indices_in_range = HeartRateFeatureService.get_sleep_epoch_window(interpolated_timestamps, epoch)
            heart_rate_values_in_range = interpolated_hr[indices_in_range]
            if len(heart_rate_values_in_range)==0:
                heart_rate_values_in_range=np.zeros(1)
            feature = HeartRateFeatureService.get_hr_statistic_feature(heart_rate_values_in_range)

            heart_rate_features.append(feature)

        return np.stack(heart_rate_features)

    @staticmethod
    def build_hrv_features_from_collection_mesa_protocol(heart_rate_collection, valid_epochs):
        heart_rate_features = []
        interpolated_timestamps = heart_rate_collection.timestamps.flatten()
        interpolated_hr = heart_rate_collection.values.flatten()

        for epoch in valid_epochs:
            indices_in_range = HeartRateFeatureService.get_sleep_epoch_window(interpolated_timestamps, epoch)
            heart_rate_values_in_range = interpolated_hr[indices_in_range]

            feature = HeartRateFeatureService.get_hr_statistic_feature(heart_rate_values_in_range)

            heart_rate_features.append(feature)

        return np.stack(heart_rate_features)

    @staticmethod
    def build_from_collection(heart_rate_collection, valid_epochs):
        heart_rate_features = []

        interpolated_timestamps, interpolated_hr = HeartRateFeatureService.interpolate_and_normalize(
            heart_rate_collection)

        for epoch in valid_epochs:
            indices_in_range = HeartRateFeatureService.get_window(interpolated_timestamps, epoch)
            heart_rate_values_in_range = interpolated_hr[indices_in_range]

            feature = HeartRateFeatureService.get_feature(heart_rate_values_in_range)

            heart_rate_features.append(feature)

        return np.array(heart_rate_features)

    @staticmethod
    def get_window(timestamps, epoch):
        start_time = epoch.timestamp - HeartRateFeatureService.WINDOW_SIZE
        end_time = epoch.timestamp + Epoch.DURATION + HeartRateFeatureService.WINDOW_SIZE
        timestamps_ravel = timestamps.ravel()
        indices_in_range = np.unravel_index(np.where((timestamps_ravel > start_time) & (timestamps_ravel < end_time)),
                                            timestamps.shape)
        return indices_in_range[0][0]

    @staticmethod
    def get_sleep_epoch_window(timestamps, epoch):
        start_time = epoch.timestamp - Epoch.DURATION
        end_time = epoch.timestamp
        timestamps_ravel = timestamps.ravel()
        indices_in_range = np.unravel_index(np.where((timestamps_ravel >= start_time) & (timestamps_ravel < end_time)),
                                            timestamps.shape)
        return indices_in_range[0][0]

    @staticmethod
    def get_hr_statistic_feature(heart_rate_values):
        heart_rate_values = np.asarray(heart_rate_values)
        min_hr = np.mean(heart_rate_values)
        max_hr = np.max(heart_rate_values)
        mean_hr = np.mean(heart_rate_values)
        skw_hr = skew(heart_rate_values)
        kurt_hr = kurtosis(heart_rate_values)
        std_hr = np.std(heart_rate_values)
        return np.asarray([min_hr, max_hr, mean_hr, skw_hr, kurt_hr, std_hr])

    @staticmethod
    def get_feature(heart_rate_values):
        return [np.std(heart_rate_values)]

    @staticmethod
    def interpolate_and_normalize(heart_rate_collection):
        timestamps = heart_rate_collection.timestamps.flatten()
        heart_rate_values = heart_rate_collection.values.flatten()
        interpolated_timestamps = np.arange(np.amin(timestamps),
                                            np.amax(timestamps), 1)
        interpolated_hr = np.interp(interpolated_timestamps, timestamps, heart_rate_values)

        interpolated_hr = utils.convolve_with_dog(interpolated_hr, HeartRateFeatureService.WINDOW_SIZE)

        scalar = np.percentile(np.abs(interpolated_hr), 90)
        interpolated_hr = interpolated_hr / scalar

        return interpolated_timestamps, interpolated_hr
