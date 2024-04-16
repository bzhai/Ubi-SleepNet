import numpy as np
import pandas as pd

from source import utils
from source.constants import Constants
from source.preprocessing.activity_count.activity_count_service import ActivityCountService
from source.preprocessing.heart_rate.heart_rate_feature_service import HeartRateService
from source.preprocessing.epoch import Epoch

class FusionOverlappingService(object):

    @staticmethod
    def get_overlapped_epochs(subject_id, valid_epochs):
        activity_count_collection = ActivityCountService.load_cropped(subject_id)
        heart_rate_collection = HeartRateService.load_cropped(subject_id)
        activity_count_timestamp = np.round(activity_count_collection.timestamps.flatten())
        heart_timestamp = np.round(heart_rate_collection.timestamps.flatten())
        invalid_epochs = []

        for i, epoch in enumerate(valid_epochs):
            act_idx = np.where((activity_count_timestamp >= (epoch.timestamp - Epoch.DURATION)) &
                               (activity_count_timestamp < epoch.timestamp))[0]
            heart_idx = np.where((heart_timestamp > epoch.timestamp - Epoch.DURATION) &
                                 (heart_timestamp < epoch.timestamp))[0]
            if (len(act_idx) == 0) | (len(heart_idx) == 0):
                invalid_epochs.append(epoch)
        # assert len(invalid_epochs) == 0, print("we found invalid_epochs")
        new_valid_epochs = [x for x in valid_epochs if x not in invalid_epochs]
        FusionOverlappingService.write_mesa_protocol(subject_id, new_valid_epochs)
        return new_valid_epochs

    @staticmethod
    def get_path_mesa_protocol(subject_id):
        return Constants.FEATURE_FILE_PATH.joinpath("mesa", subject_id + '_valid_epochs.out')

    @staticmethod
    def write_mesa_protocol(subject_id, feature):
        heart_rate_feature_path = FusionOverlappingService.get_path_mesa_protocol(subject_id)
        df = pd.DataFrame.from_records([s.to_dict() for s in feature])
        df.to_csv(heart_rate_feature_path, index=False)
