# Copy to run/env.sh, edit the paths, then `source run/env.sh` before any other run/ script.
export AUDIT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export DATA_ROOT=/path/to/data                 # prepared data (see README, "Data")
export COALIGN_DIR=$AUDIT_DIR/third_party/CoAlign
export V2XREAL_DIR=$AUDIT_DIR/third_party/V2X-Real

# raw downloads, only needed by run/02_prepare_data.sh
export V2XSIM_ROOT=/path/to/V2X-Sim-2          # contains sweeps/ and v2.0/
export V2XSIM_INFO_DIR=/path/to/v2xsim2_info   # CoAlign's v2xsim_infos_{train,val,test}.pkl
export DAIR_ROOT=/path/to/cooperative-vehicle-infrastructure   # DAIR-V2X-C
export V2XREAL_ZIPS=/path/to/v2xreal_zips      # train1.zip ... train4.zip, val.zip, test.zip

# Put the OpenCV stub first only if OpenCV is not installed (see environment/requirements.txt).
export CV2_STUB=$AUDIT_DIR/environment/cv2_stub
# Single-GPU training: a job scheduler may set these and trigger distributed mode.
unset SLURM_PROCID RANK WORLD_SIZE LOCAL_RANK
