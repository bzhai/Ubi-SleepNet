import numpy as np
import pandas as pd

from source import utils
from source.constants import Constants
from source.preprocessing.activity_count.activity_count_service import ActivityCountService
from source.preprocessing.epoch import Epoch


class ActivityCountFeatureService(object):
    WINDOW_SIZE = 10 * 30 - 15

    @staticmethod
    def load(subject_id):
        activity_count_feature_path = ActivityCountFeatureService.get_path(subject_id)
        feature = pd.read_csv(str(activity_count_feature_path)).values
        return feature

    @staticmethod
    def get_path(subject_id):
        return Constants.FEATURE_FILE_PATH.joinpath(subject_id + '_count_feature.out')

    @staticmethod
    def get_path_mesa_protocol(subject_id):
        return Constants.FEATURE_FILE_PATH.joinpath("mesa", subject_id + '_count_feature.out')

    @staticmethod
    def write(subject_id, feature):
        activity_counts_feature_path = ActivityCountFeatureService.get_path(subject_id)
        np.savetxt(activity_counts_feature_path, feature, fmt='%f')

    @staticmethod
    def write_mesa_protocol(subject_id, feature):
        activity_counts_feature_path = ActivityCountFeatureService.get_path_mesa_protocol(subject_id)
        np.savetxt(activity_counts_feature_path, feature, fmt='%f')

    @staticmethod
    def get_window(timestamps, epoch):
        start_time = epoch.timestamp - ActivityCountFeatureService.WINDOW_SIZE
        end_time = epoch.timestamp + Epoch.DURATION + ActivityCountFeatureService.WINDOW_SIZE
        timestamps_ravel = timestamps.ravel()
        indices_in_range = np.unravel_index(np.where((timestamps_ravel > start_time) & (timestamps_ravel < end_time)),
                                            timestamps.shape)
        return indices_in_range[0][0]

    @staticmethod
    def get_data_in_one_sleep_epoch(timestamps, epoch):
        start_time = epoch.timestamp - Epoch.DURATION
        end_time = epoch.timestamp
        timestamps_ravel = timestamps.ravel()
        indices_in_range = np.unravel_index(np.where((timestamps_ravel >= start_time) & (timestamps_ravel < end_time)),
                                            timestamps.shape)
        return indices_in_range[0][0]

    @staticmethod
    def build(subject_id, valid_epochs):
        """
        build activity features by a given subject id,
        Args:
            subject_id:
            valid_epochs:
            method:

        Returns:

        """
        activity_count_collection = ActivityCountService.load_cropped(subject_id)
        return ActivityCountFeatureService.agg_activity_counts_per_sleep_epoch(activity_count_collection, valid_epochs)

    @staticmethod
    def agg_activity_counts_per_sleep_epoch(activity_count_collection, valid_epochs):
        count_features = []
        # TODO I do not want to interpolate these values
        # interpolated_timestamps, interpolated_counts = ActivityCountFeatureService.interpolate(
        #     activity_count_collection)
        interpolated_timestamps = activity_count_collection.timestamps.flatten()
        interpolated_counts = activity_count_collection.values.flatten()
        for epoch in valid_epochs:
            # TODO here we don't use author's 10 minutes window function

            # indices_in_range = ActivityCountFeatureService.get_window(interpolated_timestamps, epoch)
            indices_in_range = ActivityCountFeatureService.get_data_in_one_sleep_epoch(interpolated_timestamps, epoch)
            activity_counts_in_range = interpolated_counts[indices_in_range]

            feature = np.sum(activity_counts_in_range)
            count_features.append(feature)

        return np.array(count_features)

    @staticmethod
    def build_mesa_protocol(subject_id, valid_epochs):
        activity_count_collection = ActivityCountService.load_cropped(subject_id)
        return ActivityCountFeatureService.agg_activity_counts_per_sleep_epoch_using_mesa_protocol(
            activity_count_collection, valid_epochs)

    @staticmethod
    def build_write_mesa_raw_acc_protocol(subject_id, valid_epochs, hz):
        raw_acc_data = ActivityCountService.get_cropped_raw_data_file_path(subject_id, hz)
        raw_df = pd.read_csv(raw_acc_data, sep=' ')
        raw_df.columns = ['timestamp', 'x', 'y', 'z']
        raw_df['timestamp'] = raw_df['timestamp'].astype(float)
        # interpolated_timestamps = activity_count_collection.timestamps.flatten()
        # interpolated_counts = activity_count_collection.values.flatten()
        cropped_data = []
        for epoch in valid_epochs:
            start_time = epoch.timestamp - Epoch.DURATION
            end_time = epoch.timestamp
            acc_data = raw_df[(raw_df['timestamp'] >= start_time) & (raw_df['timestamp'] < end_time)].copy(deep=True)
            if acc_data.shape[0] != hz*Epoch.DURATION:  # interpolation
                timestamps = acc_data['timestamp'].values.toarray()
                interpolated_timestamps = np.arange(start_time,
                                                    end_time, 1)
                for i in ['x', 'y', 'z']:
                    acc_data[i] = np.interp(interpolated_timestamps, timestamps, acc_data[i].values)
            cropped_data.append(acc_data)
        cropped_data_df = pd.concat(cropped_data, axis=0)
        cropped_data_df.to_csv(ActivityCountService.get_cropped_raw_data_file_path(subject_id, hz), sep=' ',
                               index=False)
            # timestamps_ravel = timestamps.ravel()
            # indices_in_range = np.unravel_index(np.where((timestamps_ravel >= start_time) & (timestamps_ravel < end_time)),
            #                                     timestamps.shape)
            # indices_in_range = ActivityCountFeatureService.get_data_in_one_sleep_epoch(interpolated_timestamps, epoch)
            # activity_counts_in_range = interpolated_counts[indices_in_range]
            # feature = np.sum(activity_counts_in_range)
            # count_features.append(feature)

    @staticmethod
    def agg_activity_counts_per_sleep_epoch_using_mesa_protocol(activity_count_collection, valid_epochs):
        """
        This method will use mesa protocol which removes sleep epochs that do not have activity counts.
        Args:
            activity_count_collection:
            valid_epochs:
        Returns:

        """
        count_features = []

        interpolated_timestamps = activity_count_collection.timestamps.flatten()
        interpolated_counts = activity_count_collection.values.flatten()
        for epoch in valid_epochs:
            indices_in_range = ActivityCountFeatureService.get_data_in_one_sleep_epoch(interpolated_timestamps, epoch)
            activity_counts_in_range = interpolated_counts[indices_in_range]

            feature = np.sum(activity_counts_in_range)
            count_features.append(feature)

        return np.array(count_features)

    @staticmethod
    def build_from_collection(activity_count_collection, valid_epochs):
        """
        This is the method used in the original paper. for feature extraction
        Args:
            activity_count_collection:
            valid_epochs:

        Returns:

        """
        count_features = []

        interpolated_timestamps, interpolated_counts = ActivityCountFeatureService.interpolate(
            activity_count_collection)

        for epoch in valid_epochs:
            indices_in_range = ActivityCountFeatureService.get_window(interpolated_timestamps, epoch)
            activity_counts_in_range = interpolated_counts[indices_in_range]

            feature = ActivityCountFeatureService.get_feature(activity_counts_in_range)
            count_features.append(feature)

        return np.array(count_features)

    @staticmethod
    def get_feature(count_values):
        convolution = utils.smooth_gauss(count_values.flatten(), np.shape(count_values.flatten())[0])
        return np.array([convolution])

    @staticmethod
    def interpolate(activity_count_collection):
        timestamps = activity_count_collection.timestamps.flatten()
        activity_count_values = activity_count_collection.values.flatten()
        interpolated_timestamps = np.arange(np.amin(timestamps),
                                            np.amax(timestamps), 1)
        interpolated_counts = np.interp(interpolated_timestamps, timestamps, activity_count_values)
        return interpolated_timestamps, interpolated_counts

    # @staticmethod
    # def sum_up(activity_count_collection):
    #     timestamps = activity_count_collection.timestamps.flatten()
    #     activity_count_values = activity_count_collection.values.flatten()
    #     interpolated_timestamps = np.arange(np.floor(np.amin(timestamps)),
    #                                         np.ceil(np.amax(timestamps)), 1)
    #     for i in len(
    #     interpolated_counts = np.interp(interpolated_timestamps, timestamps, activity_count_values)
    #     return interpolated_timestamps, interpolated_counts