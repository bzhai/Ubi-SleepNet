from source.constants import Constants
from source.preprocessing.activity_count.activity_count_feature_service import ActivityCountFeatureService
from source.preprocessing.heart_rate.heart_rate_feature_service import HeartRateFeatureService
from source.preprocessing.psg.psg_label_service import PSGLabelService
from source.preprocessing.raw_data_processor import RawDataProcessor
from source.preprocessing.time.time_based_feature_service import TimeBasedFeatureService
from source.preprocessing.fusion_overlapping_service import FusionOverlappingService

class FusionFeatureBuilder(object):

    @staticmethod
    def build(subject_id):
        if Constants.VERBOSE:
            print("Processing PID %s" % subject_id)
            print("Getting valid epochs...")
        valid_epochs = RawDataProcessor.get_valid_epochs(subject_id)

        if Constants.VERBOSE:
            print(f"Building features for ...")

        # valid_epochs = FusionOverlappingService.get_overlapped_epochs(subject_id, valid_epochs)
        FusionFeatureBuilder.__build_from_wearables(subject_id, valid_epochs)
        FusionFeatureBuilder.__build_from_time(subject_id, valid_epochs)
        FusionFeatureBuilder.__build_labels(subject_id, valid_epochs)

    @staticmethod
    def build_mesa_protocol(subject_id, acc_hz=1):
        if Constants.VERBOSE:
            print("Processing PID %s" % subject_id)
            print("Getting valid epochs...")
        valid_epochs = RawDataProcessor.get_valid_epochs(subject_id)

        if Constants.VERBOSE:
            print(f"Building features for ...")
        # TODO here we need figure out why the author's method failed.
        valid_epochs = FusionOverlappingService.get_overlapped_epochs(subject_id, valid_epochs)
        FusionFeatureBuilder.__build_write_raw_acc_mesa_protocol(subject_id, valid_epochs, acc_hz)  # raw accelerometer data
        FusionFeatureBuilder.__build_from_wearables_mesa_protocol(subject_id, valid_epochs)  # feature based on 30s
        FusionFeatureBuilder.__build_from_time_mesa_protocol(subject_id, valid_epochs)
        FusionFeatureBuilder.__build_labels_mesa_protocol(subject_id, valid_epochs)


    @staticmethod
    def __build_from_wearables(subject_id, valid_epochs):
        count_feature = ActivityCountFeatureService.build(subject_id, valid_epochs)
        heart_rate_feature = HeartRateFeatureService.build(subject_id, valid_epochs)
        ActivityCountFeatureService.write(subject_id, count_feature)
        HeartRateFeatureService.write(subject_id, heart_rate_feature)

    @staticmethod
    def __build_from_time(subject_id, valid_epochs):

        circadian_feature = TimeBasedFeatureService.build_circadian_model(subject_id, valid_epochs)
        cosine_feature = TimeBasedFeatureService.build_cosine(valid_epochs)
        time_feature = TimeBasedFeatureService.build_time(valid_epochs)
        TimeBasedFeatureService.write_circadian_model(subject_id, circadian_feature)
        TimeBasedFeatureService.write_cosine(subject_id, cosine_feature)
        TimeBasedFeatureService.write_time(subject_id, time_feature)

    @staticmethod
    def __build_labels(subject_id, valid_epochs):
        psg_labels = PSGLabelService.build(subject_id, valid_epochs)
        PSGLabelService.write(subject_id, psg_labels)

    # ###### mesa protocol start from here #######
    # The mesa protocol will write all the features into it's own folder.
    @staticmethod
    def __build_labels_mesa_protocol(subject_id, valid_epochs):
        psg_labels = PSGLabelService.build(subject_id, valid_epochs)
        PSGLabelService.write_mesa_protocol(subject_id, psg_labels)
    @staticmethod
    def __build_write_raw_acc_mesa_protocol(subject_id, valid_epochs, acc_hz):
        ActivityCountFeatureService.build_write_mesa_raw_acc_protocol(subject_id, valid_epochs, acc_hz)

    @staticmethod
    def __build_from_wearables_mesa_protocol(subject_id, valid_epochs):
        count_feature = ActivityCountFeatureService.build_mesa_protocol(subject_id, valid_epochs)
        heart_rate_feature = HeartRateFeatureService.build_mesa_protocol(subject_id, valid_epochs)
        ActivityCountFeatureService.write_mesa_protocol(subject_id, count_feature)
        HeartRateFeatureService.write_mesa_protocol(subject_id, heart_rate_feature)

    @staticmethod
    def __build_from_time_mesa_protocol(subject_id, valid_epochs):

        # circadian_feature = TimeBasedFeatureService.bu
        # ild_circadian_model(subject_id, valid_epochs)
        cosine_feature = TimeBasedFeatureService.build_cosine(valid_epochs)
        time_feature = TimeBasedFeatureService.build_time(valid_epochs)

        # TimeBasedFeatureService.write_circadian_model(subject_id, circadian_feature)
        TimeBasedFeatureService.write_cosine_mesa_protocol(subject_id, cosine_feature)
        TimeBasedFeatureService.write_time_mesa_protocol(subject_id, time_feature)