#!/usr/bin/env bash
set -e

cd /media/deen/Extended-Linux/vlfm
VLFM_PYTHON="/media/deen/Extended-Linux/conda/envs/vlfm/bin/vlfm-python"
LOG_DIR="/media/deen/Extended-Linux/vlfm/logs/vlm_servers"
mkdir -p "$LOG_DIR"

# 1. GroundingDINO (12181)
GROUNDING_DINO_CONFIG="GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py" \
GROUNDING_DINO_WEIGHTS="data/groundingdino_swint_ogc.pth" \
GROUNDING_DINO_PORT="12181" \
"$VLFM_PYTHON" -m vlfm.vlm.grounding_dino --port 12181 \
  > "$LOG_DIR/grounding_dino.log" 2>&1 &
PID_GD=$!
sleep 8

# 2. BLIP-2 ITM (12182)
BLIP2ITM_PORT="12182" \
"$VLFM_PYTHON" -m vlfm.vlm.blip2itm --port 12182 \
  > "$LOG_DIR/blip2itm.log" 2>&1 &
PID_BLIP=$!
sleep 10

# 3. MobileSAM (12183)
MOBILE_SAM_CHECKPOINT="${MOBILE_SAM_CHECKPOINT:-data/mobile_sam.pt}" \
SAM_PORT="12183" \
"$VLFM_PYTHON" -m vlfm.vlm.sam --port 12183 \
  > "$LOG_DIR/sam.log" 2>&1 &
PID_SAM=$!
sleep 6

# 4. YOLOv7 (12184)
YOLOV7_PORT="12184" \
"$VLFM_PYTHON" -m vlfm.vlm.yolov7 --port 12184 \
  > "$LOG_DIR/yolov7.log" 2>&1 &
PID_YOLO=$!
sleep 6

echo "Started PIDs -> GD:$PID_GD BLIP:$PID_BLIP SAM:$PID_SAM YOLO:$PID_YOLO"
echo "Stop all with: kill $PID_GD $PID_BLIP $PID_SAM $PID_YOLO"
echo "To check the status - tail -n 20 logs/vlm_servers/*.log"
