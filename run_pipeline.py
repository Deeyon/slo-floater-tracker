import os

from pipeline.extract import extract_slo
from pipeline.preprocess import preprocess_frames
from pipeline.tracking import apply_tracking

extract_slo(
    "data/raw/SLOstreamfile.h5", #TODO : pass the file name and other info through command line arguments
    "data/extracted/frames",
    "data/extracted/metadata.csv"
)

preprocess_frames(
    "data/extracted/frames",
    "data/preprocessed/frames"
)

#TODO : get the file name and other info from command line arguments
# apply_tracking(
#     "data/raw/Tracking_*.h5",
#     "data/extracted/metadata.csv",
#     "data/preprocessed/frames",
#     "data/tracked/frames"
# )