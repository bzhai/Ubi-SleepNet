import time

from source.analysis.figures.data_plot_builder import DataPlotBuilder
from source.analysis.setup.subject_builder import SubjectBuilder
from source.preprocessing.activity_count.activity_count_service import ActivityCountService
from source.preprocessing.fusion_feature_builder import FusionFeatureBuilder
from source.preprocessing.raw_data_processor import RawDataProcessor
from source.preprocessing.time.circadian_service import CircadianService
from source.preprocessing.feature_builder import FeatureBuilder

def run_preprocessing(subject_set, clean=False, build=False, method="mesa", hz=1):
    start_time = time.time()

    if clean:
        for subject in subject_set:
            print("Cropping data from subject " + str(subject) + "...")
            RawDataProcessor.crop_all(str(subject), hz=hz)

    # ActivityCountService.build_activity_counts()  # This uses MATLAB, but has been replaced with a python implementation
    # CircadianService.build_circadian_model() # requires MATLAB to run
    # CircadianService.build_circadian_mesa()
    if build:
        for subject in subject_set:
            if method == "mesa":
                FusionFeatureBuilder.build_mesa_protocol(str(subject), hz)
            # FeatureBuilder.build(str(subject))
            else:
                FusionFeatureBuilder.build(str(subject))
    end_time = time.time()
    print("Execution took " + str((end_time - start_time) / 60) + " minutes")


subject_ids = SubjectBuilder.get_all_subject_ids()
run_preprocessing(subject_ids, clean=True, build=True, method="mesa", hz=1)

# for subject in subject_ids:
#     DataPlotBuilder.make_data_demo(subject, True)
