import os

from pipeline.extract import extract_slo
from pipeline.preprocess import preprocess_frames
from pipeline.preprocess2 import preprocess_frames as preprocess_frames2
from pipeline.tracking import apply_tracking

from pipeline.temporal_bg_sub import temporal_bg_subtraction

# extract_slo(
#     "data/raw/SLOstreamfile.h5", #TODO : pass the file name and other info through command line arguments
#     "data/extracted/frames",
#     "data/extracted/metadata.csv"
# )

preprocess_frames2(
    "data/extracted/frames",
    "data/preprocessed/frames"
)

# temporal_bg_subtraction(
#     "data/preprocessed/frames",
#     "data/temporal_bg_sub_output"
# )

#TODO : get the file name and other info from command line arguments
# apply_tracking(
#     "data/raw/Tracking_*.h5",
#     "data/extracted/metadata.csv",
#     "data/preprocessed/frames",
#     "data/tracked/frames"
# )

# 53.7 seconds standard