import numpy as np
import pandas as pd
import os

from source import utils
from source.constants import Constants
from source.preprocessing.motion.motion_collection import MotionCollection


class MotionService(object):

    @staticmethod
    def load_raw(subject_id):
        raw_motion_path = MotionService.get_raw_file_path(subject_id)
        motion_array = MotionService.load(raw_motion_path)
        motion_array = utils.remove_repeats(motion_array)
        return MotionCollection(subject_id=subject_id, data=motion_array)

    @staticmethod
    def load_cropped(subject_id):
        cropped_motion_path = MotionService.get_cropped_file_path(subject_id)
        motion_array = MotionService.load(cropped_motion_path)
        return MotionCollection(subject_id=subject_id, data=motion_array)

    @staticmethod
    def load(motion_file, delimiter=' '):
        motion_array = pd.read_csv(str(motion_file), delimiter=delimiter).values
        return motion_array

    @staticmethod
    def write(motion_collection):
        motion_output_path = MotionService.get_cropped_file_path(motion_collection.subject_id)
        np.savetxt(motion_output_path, motion_collection.data, fmt='%f')

    @staticmethod
    def crop(motion_collection, interval):
        subject_id = motion_collection.subject_id
        timestamps = motion_collection.timestamps
        valid_indices = ((timestamps >= interval.start_time)
                         & (timestamps < interval.end_time)).nonzero()[0]

        cropped_data = motion_collection.data[valid_indices, :]
        return MotionCollection(subject_id=subject_id, data=cropped_data)

    @staticmethod
    def get_cropped_file_path(subject_id):
        return Constants.CROPPED_FILE_PATH.joinpath(subject_id + "_cleaned_motion.out")

    @staticmethod
    def get_raw_file_path(subject_id):
        project_root = Constants.RAW_PATH
        # project_root = utils.get_project_root()
        # return project_root.joinpath('data/motion/' + subject_id + '_acceleration.txt')
        return os.path.join(project_root, 'motion', subject_id + '_acceleration.txt')

    @staticmethod
    def up_down_sampling_xyz_from_collection_write(motion_collection, interval, hz):
        values = motion_collection.values
        new_index = np.arange(round(interval.start_time), round(interval.end_time), 1/hz)
        data_list = [np.expand_dims(new_index, -1)]
        for ch in np.arange(values.shape[1]):
            tmp_data = np.interp(new_index, motion_collection.timestamps, values[:, ch])
            data_list.append(np.expand_dims(tmp_data, -1))
        data = np.hstack(data_list)

        motion_output_path = Constants.CROPPED_FILE_PATH.joinpath(
            motion_collection.subject_id + r"_cleaned_resampled_%s_hz.out" % hz)
        np.savetxt(motion_output_path, data, fmt='%f')