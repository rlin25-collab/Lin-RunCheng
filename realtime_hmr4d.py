import cv2
import torch
import pytorch_lightning as pl
import numpy as np
import argparse
from hmr4d.utils.pylogger import Log
import hydra
from hydra import initialize_config_module, compose
from pathlib import Path
from pytorch3d.transforms import quaternion_to_matrix
from collections import deque
import threading
import time
from queue import Queue
from ultralytics import YOLO
import tempfile
import os
import io

from hmr4d.configs import register_store_gvhmr
from hmr4d.utils.video_io_utils import get_video_lwh, get_writer
from hmr4d.utils.vis.cv2_utils import draw_bbx_xyxy_on_image_batch, draw_coco17_skeleton_batch

from hmr4d.utils.preproc import Extractor, VitPoseExtractor
from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy, estimate_K, create_camera_sensor
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
from hmr4d.utils.net_utils import detach_to_cpu, to_cuda, moving_average_smooth
from hmr4d.utils.smplx_utils import make_smplx
from hmr4d.utils.vis.renderer import Renderer, get_global_cameras_static, get_ground_params_from_points
from hmr4d.utils.geo_transform import apply_T_on_points, compute_T_ayfz2ay, compute_cam_angvel
from einops import einsum
import warnings
warnings.filterwarnings("ignore")


class RealtimeTracker:
    """Frame-by-frame tracker using YOLO for real-time processing"""
    
    def __init__(self, model_path="inputs/checkpoints/yolo/yolov8x.pt"):
        from hmr4d import PROJ_ROOT
        model_path = PROJ_ROOT / model_path if not Path(model_path).is_absolute() else Path(model_path)
        
        # Initialize YOLO
        self.yolo = YOLO(model_path)
        self.track_history = {}
        self.track_id_counter = 0
        self.conf_threshold = 0.5
        self.iou_threshold = 0.5
        
        # For smoothing
        self.bbox_history = deque(maxlen=5)
        
    def track_frame(self, frame):
        """Track single frame and return bounding box of the most prominent person"""
        
        # Run YOLO detection on single frame
        results = self.yolo(frame, conf=self.conf_threshold, classes=0, verbose=False)
        
        if len(results) == 0 or results[0].boxes is None or len(results[0].boxes) == 0:
            # Try to use last known bbox if available
            if len(self.bbox_history) > 0:
                return self.bbox_history[-1].clone()
            return None
        
        # Get all person detections
        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu()  # (N, 4)
        conf = boxes.conf.cpu()  # (N,)
        
        if len(xyxy) == 0:
            return None
        
        # Select the largest bounding box (most prominent person)
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        largest_idx = torch.argmax(areas)
        
        selected_bbox = xyxy[largest_idx].float()
        
        # Add to history for smoothing
        self.bbox_history.append(selected_bbox)
        
        # Apply smoothing if we have enough history
        if len(self.bbox_history) >= 3:
            bbox_tensor = torch.stack(list(self.bbox_history))
            smoothed = moving_average_smooth(bbox_tensor, window_size=3, dim=0)
            return smoothed[-1]
        
        return selected_bbox


class DirectFeatureExtractor:
    """Direct feature extraction without creating video files"""
    
    def __init__(self):
        # Try to initialize the models directly
        self.vitpose_model = None
        self.vit_model = None
        self.initialized = False
        
        try:
            # Initialize ViTPose model directly
            from hmr4d.utils.preproc.vitpose_model import ViTPoseModel
            self.vitpose_model = ViTPoseModel()
            self.initialized = True
            Log.info("Direct ViTPose model initialized")
        except:
            Log.warning("Could not initialize direct ViTPose model, will use video-based extraction")
            
    def extract_pose_direct(self, frame, bbox_xys):
        """Extract pose directly from frame"""
        if not self.initialized or self.vitpose_model is None:
            return None
            
        try:
            # Crop and preprocess frame based on bbox
            x, y, s = bbox_xys
            
            # Calculate crop region
            left = int(x - s/2)
            top = int(y - s/2)
            right = int(x + s/2)
            bottom = int(y + s/2)
            
            # Ensure bounds are valid
            h, w = frame.shape[:2]
            left = max(0, left)
            top = max(0, top)
            right = min(w, right)
            bottom = min(h, bottom)
            
            # Crop and resize
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                return None
                
            # Resize to model input size (typically 256x256 or 384x384)
            crop_resized = cv2.resize(crop, (256, 256))
            
            # Run pose estimation
            keypoints = self.vitpose_model.predict(crop_resized)
            
            # Transform keypoints back to original frame coordinates
            if keypoints is not None:
                scale_x = (right - left) / 256
                scale_y = (bottom - top) / 256
                keypoints[:, 0] = keypoints[:, 0] * scale_x + left
                keypoints[:, 1] = keypoints[:, 1] * scale_y + top
                
            return keypoints
            
        except Exception as e:
            Log.warning(f"Direct pose extraction failed: {e}")
            return None


class SlidingWindowProcessor:
    """Process frames using a sliding window approach for minimal latency"""
    
    def __init__(self, window_size=20, min_frames=5, use_direct=True):
        self.window_size = window_size
        self.min_frames = min_frames
        self.use_direct = use_direct
        
        # Initialize extractors
        if use_direct:
            self.direct_extractor = DirectFeatureExtractor()
        
        # Fallback to original extractors
        self.vitpose_extractor = VitPoseExtractor()
        self.feature_extractor = Extractor()
        
        # Sliding window buffers
        self.frame_window = deque(maxlen=window_size)
        self.bbox_window = deque(maxlen=window_size)
        self.vitpose_window = deque(maxlen=window_size)
        self.feature_window = deque(maxlen=window_size)
        
        # Cache for recent results
        self.last_process_time = 0
        self.process_interval = 0.1  # Process at most every 100ms
        
        # Use in-memory video buffer instead of file
        self.use_memory_buffer = True
        
    def add_frame(self, frame, bbox):
        """Add a new frame to the sliding window"""
        self.frame_window.append(frame)
        self.bbox_window.append(bbox)
        
        # Try direct extraction for the latest frame
        if self.use_direct and self.direct_extractor.initialized and bbox is not None:
            bbox_xys = get_bbx_xys_from_xyxy(bbox.unsqueeze(0), base_enlarge=1.2).float().squeeze(0)
            pose = self.direct_extractor.extract_pose_direct(frame, bbox_xys)
            if pose is not None:
                self.vitpose_window.append(torch.from_numpy(pose).float())
        
    def should_process(self):
        """Check if we should process the current window"""
        if len(self.frame_window) < self.min_frames:
            return False
        
        current_time = time.time()
        if current_time - self.last_process_time < self.process_interval:
            return False
            
        return True
        
    def process_current_window_memory(self):
        """Process window using in-memory video buffer (no file creation)"""
        if len(self.frame_window) < self.min_frames:
            return None, None
            
        try:
            frames_list = list(self.frame_window)
            bbox_list = list(self.bbox_window)
            
            # Create in-memory video buffer
            import imageio
            import io
            
            # Create virtual video in memory
            height, width = frames_list[0].shape[:2]
            memory_buffer = io.BytesIO()
            
            # Use imageio-ffmpeg to write to memory
            writer = imageio.get_writer(memory_buffer, format='mp4', fps=30, 
                                       codec='h264', pixelformat='yuv420p')
            
            for frame in frames_list:
                if frame.dtype != np.uint8:
                    frame = (frame * 255).astype(np.uint8)
                writer.append_data(frame)
            writer.close()
            
            # Process from memory buffer
            memory_buffer.seek(0)
            video_data = memory_buffer.getvalue()
            
            # Create temporary file only for processing (much faster than before)
            with tempfile.NamedTemporaryFile(suffix='.mp4', delete=True) as tmp_file:
                tmp_file.write(video_data)
                tmp_file.flush()
                
                # Process video
                bbx_xys_batch = []
                for bbx in bbox_list:
                    if bbx is not None:
                        bbx_xys = get_bbx_xys_from_xyxy(bbx.unsqueeze(0), base_enlarge=1.2).float().squeeze(0)
                    else:
                        bbx_xys = torch.tensor([width/2, height/2, min(width, height)/2])
                    bbx_xys_batch.append(bbx_xys)
                
                bbx_xys_batch = torch.stack(bbx_xys_batch)
                
                # Extract features
                vitpose_batch = self.vitpose_extractor.extract(tmp_file.name, bbx_xys_batch)
                features_batch = self.feature_extractor.extract_video_features(tmp_file.name, bbx_xys_batch)
            
            # Update windows
            for i in range(len(vitpose_batch)):
                if i < len(self.vitpose_window):
                    self.vitpose_window[i] = vitpose_batch[i]
                else:
                    self.vitpose_window.append(vitpose_batch[i])
                    
                if i < len(self.feature_window):
                    self.feature_window[i] = features_batch[i]
                else:
                    self.feature_window.append(features_batch[i])
            
            self.last_process_time = time.time()
            return vitpose_batch[-1], features_batch[-1]
            
        except Exception as e:
            Log.warning(f"Memory buffer processing failed: {e}, falling back to file method")
            return self.process_current_window_file()
    
    def process_current_window_file(self):
        """Fallback: Process using temporary file"""
        if len(self.frame_window) < self.min_frames:
            return None, None
            
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_file:
            temp_video_path = tmp_file.name
        
        try:
            frames_list = list(self.frame_window)
            bbox_list = list(self.bbox_window)
            
            # Write frames to temporary video
            height, width = frames_list[0].shape[:2]
            writer = get_writer(temp_video_path, fps=30, crf=23)
            
            for frame in frames_list:
                if isinstance(frame, torch.Tensor):
                    frame = frame.cpu().numpy()
                if frame.dtype != np.uint8:
                    frame = (frame * 255).astype(np.uint8)
                writer.write_frame(frame)
            writer.close()
            
            # Convert bboxes
            bbx_xys_batch = []
            for bbx in bbox_list:
                if bbx is not None:
                    bbx_xys = get_bbx_xys_from_xyxy(bbx.unsqueeze(0), base_enlarge=1.2).float().squeeze(0)
                else:
                    bbx_xys = torch.tensor([width/2, height/2, min(width, height)/2])
                bbx_xys_batch.append(bbx_xys)
            
            bbx_xys_batch = torch.stack(bbx_xys_batch)
            
            # Extract VitPose and features
            vitpose_batch = self.vitpose_extractor.extract(temp_video_path, bbx_xys_batch)
            features_batch = self.feature_extractor.extract_video_features(temp_video_path, bbx_xys_batch)
            
            # Update windows
            for i in range(len(vitpose_batch)):
                if i < len(self.vitpose_window):
                    self.vitpose_window[i] = vitpose_batch[i]
                else:
                    self.vitpose_window.append(vitpose_batch[i])
                    
                if i < len(self.feature_window):
                    self.feature_window[i] = features_batch[i]
                else:
                    self.feature_window.append(features_batch[i])
            
            self.last_process_time = time.time()
            return vitpose_batch[-1], features_batch[-1]
            
        finally:
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
    
    def process_current_window(self):
        """Process the current sliding window"""
        if self.use_memory_buffer:
            return self.process_current_window_memory()
        else:
            return self.process_current_window_file()
                
    def get_window_data(self):
        """Get all data from the current window for HMR4D processing"""
        if len(self.vitpose_window) < self.min_frames:
            return None
            
        return {
            'frames': list(self.frame_window),
            'bboxes': list(self.bbox_window),
            'vitposes': list(self.vitpose_window),
            'features': list(self.feature_window)
        }


class SimpleRealtimeProcessor:
    """Simplified processor for 2D tracking and pose only"""
    
    def __init__(self, camera_id=0, window_size=5):
        self.camera_id = camera_id
        self.window_size = window_size
        self._initialize()
        
    def _initialize(self):
        """Initialize camera and models"""
        # Open camera
        self.cap = cv2.VideoCapture(self.camera_id)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Initialize tracker
        self.tracker = RealtimeTracker()
        
        # Try direct extraction first
        self.direct_extractor = DirectFeatureExtractor()
        
        # Sliding window for pose
        self.sliding_processor = SlidingWindowProcessor(
            window_size=self.window_size,
            min_frames=3,
            use_direct=True
        )
        
        self.last_vitpose = None
        
        Log.info(f"Simple processor initialized: {self.width}x{self.height}")
        
    def run(self):
        """Run simple tracking and pose estimation"""
        Log.info("Starting simple real-time processing (2D only)...")
        Log.info("Press 'q' to quit, 's' to save screenshot")
        
        frame_count = 0
        fps_counter = deque(maxlen=30)
        
        try:
            while True:
                start_time = time.time()
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Track person
                bbx_xyxy = self.tracker.track_frame(frame)
                display_frame = frame.copy()
                
                if bbx_xyxy is not None:
                    # Draw bounding box
                    x1, y1, x2, y2 = bbx_xyxy.cpu().numpy().astype(int)
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Add to sliding window
                    self.sliding_processor.add_frame(frame, bbx_xyxy)
                    
                    # Process if ready
                    if self.sliding_processor.should_process():
                        vitpose, _ = self.sliding_processor.process_current_window()
                        if vitpose is not None:
                            self.last_vitpose = vitpose
                
                # Draw pose if available
                if self.last_vitpose is not None:
                    keypoints = self.last_vitpose.cpu().numpy() if torch.is_tensor(self.last_vitpose) else self.last_vitpose
                    
                    # COCO skeleton connections
                    skeleton_connections = [
                        (0, 1), (0, 2), (1, 3), (2, 4),  # Head
                        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
                        (5, 11), (6, 12), (11, 12),  # Torso
                        (11, 13), (13, 15), (12, 14), (14, 16)  # Legs
                    ]
                    
                    # Draw keypoints
                    for i, point in enumerate(keypoints):
                        if len(point) >= 2:
                            x, y = point[:2]
                            conf = point[2] if len(point) > 2 else 1.0
                            if conf > 0.3:
                                cv2.circle(display_frame, (int(x), int(y)), 4, (0, 0, 255), -1)
                                cv2.circle(display_frame, (int(x), int(y)), 5, (255, 255, 255), 1)
                    
                    # Draw connections
                    for (i, j) in skeleton_connections:
                        if i < len(keypoints) and j < len(keypoints):
                            conf_i = keypoints[i][2] if len(keypoints[i]) > 2 else 1.0
                            conf_j = keypoints[j][2] if len(keypoints[j]) > 2 else 1.0
                            if conf_i > 0.3 and conf_j > 0.3:
                                pt1 = (int(keypoints[i][0]), int(keypoints[i][1]))
                                pt2 = (int(keypoints[j][0]), int(keypoints[j][1]))
                                cv2.line(display_frame, pt1, pt2, (0, 255, 255), 2)
                
                # Calculate FPS
                fps = 1.0 / (time.time() - start_time) if (time.time() - start_time) > 0 else 0
                fps_counter.append(fps)
                avg_fps = np.mean(fps_counter) if len(fps_counter) > 0 else 0
                
                # Display status
                cv2.putText(display_frame, f"FPS: {avg_fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(display_frame, f"Frame: {frame_count}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(display_frame, "Mode: Simple (2D Only)", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                if self.last_vitpose is not None:
                    cv2.putText(display_frame, "2D Pose: ACTIVE", (10, 120),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                cv2.imshow("Simple HMR4D Tracker", display_frame)
                
                # Handle keyboard
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    screenshot_path = f"screenshot_simple_{frame_count}.jpg"
                    cv2.imwrite(screenshot_path, display_frame)
                    Log.info(f"Screenshot saved to {screenshot_path}")
                    
                frame_count += 1
                
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            Log.info("Simple mode stopped")


class RealtimeHMR4DProcessor:
    """Real-time HMR4D processor with minimal latency using sliding window"""
    
    def __init__(self, 
                 camera_id=0,
                 window_size=20,
                 min_frames=5,
                 f_mm=24,
                 output_path=None,
                 save_output=False,
                 visualization_mode='both',
                 width=None,
                 height=None):
        
        self.camera_id = camera_id
        self.window_size = window_size
        self.min_frames = min_frames
        self.f_mm = f_mm
        self.output_path = output_path
        self.save_output = save_output
        self.visualization_mode = visualization_mode
        
        # Initialize components
        self._initialize_camera(width, height)
        self._initialize_models()
        self._initialize_renderer()
        
        # For real-time display
        self.last_vitpose = None
        self.last_hmr4d_result = None
        self.last_hmr4d_update = 0
        self.hmr4d_update_interval = 0.2  # Update HMR4D every 200ms
        
        self.frame_count = 0
        
    def _initialize_camera(self, width=None, height=None):
        """Initialize camera capture"""
        Log.info(f"Initializing camera {self.camera_id}")
        
        # Open camera
        if isinstance(self.camera_id, str):
            self.cap = cv2.VideoCapture(self.camera_id)
        else:
            self.cap = cv2.VideoCapture(self.camera_id)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {self.camera_id}")
        
        # Set camera properties
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
        # Get actual properties
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30
        
        Log.info(f"Camera initialized: {self.width}x{self.height} @ {self.fps}fps")
        
        # Camera intrinsics
        if self.f_mm is not None:
            self.K_fullimg = create_camera_sensor(self.width, self.height, self.f_mm)[2]
        else:
            self.K_fullimg = estimate_K(self.width, self.height)
        
    def _initialize_models(self):
        """Initialize HMR4D models"""
        Log.info("Initializing models...")
        
        # Initialize config
        with initialize_config_module(version_base="1.3", config_module=f"hmr4d.configs"):
            overrides = [
                f"video_name=realtime_camera",
                f"static_cam=True",
                f"verbose=False",
                f"use_dpvo=False",
            ]
            if self.f_mm is not None:
                overrides.append(f"f_mm={self.f_mm}")
            
            register_store_gvhmr()
            self.cfg = compose(config_name="demo", overrides=overrides)
        
        # Load models
        self.tracker = RealtimeTracker()
        self.sliding_processor = SlidingWindowProcessor(
            window_size=self.window_size,
            min_frames=self.min_frames,
            use_direct=True  # Try to use direct extraction
        )
        
        # Load HMR4D model
        Log.info("Loading HMR4D model...")
        self.hmr4d_model: DemoPL = hydra.utils.instantiate(self.cfg.model, _recursive_=False)
        self.hmr4d_model.load_pretrained_model(self.cfg.ckpt_path)
        self.hmr4d_model = self.hmr4d_model.eval().cuda()
        
        # SMPL models
        self.smplx = make_smplx("supermotion").cuda()
        self.smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").cuda()
        self.faces_smpl = make_smplx("smpl").faces
        self.J_regressor = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt").cuda()
        
        Log.info("Models initialized successfully")
        
    def _initialize_renderer(self):
        """Initialize renderer for visualization"""
        self.renderer_incam = Renderer(
            self.width, self.height, 
            device="cuda", 
            faces=self.faces_smpl, 
            K=self.K_fullimg
        )
        
        # For global view
        _, _, K_global = create_camera_sensor(self.width, self.height, 24)
        self.renderer_global = Renderer(
            self.width, self.height,
            device="cuda",
            faces=self.faces_smpl,
            K=K_global
        )
    
    def run_hmr4d_on_window(self):
        """Run HMR4D on the current sliding window"""
        window_data = self.sliding_processor.get_window_data()
        if window_data is None:
            return None
            
        try:
            # Prepare data for HMR4D
            length = len(window_data['features'])
            
            # Convert bboxes to bbx_xys
            bbx_xys_list = []
            for bbx in window_data['bboxes']:
                if bbx is not None:
                    bbx_xys = get_bbx_xys_from_xyxy(bbx.unsqueeze(0), base_enlarge=1.2).float().squeeze(0)
                else:
                    bbx_xys = torch.tensor([self.width/2, self.height/2, min(self.width, self.height)/2])
                bbx_xys_list.append(bbx_xys)
            
            bbx_xys_batch = torch.stack(bbx_xys_list)
            vitpose_batch = torch.stack(window_data['vitposes'])
            features_batch = torch.stack(window_data['features'])
            
            # Static camera - no rotation
            R_w2c = torch.eye(3).repeat(length, 1, 1)
            
            # Prepare data dict
            data = {
                "length": torch.tensor(length),
                "bbx_xys": bbx_xys_batch,
                "kp2d": vitpose_batch,
                "K_fullimg": self.K_fullimg.repeat(length, 1, 1),
                "cam_angvel": compute_cam_angvel(R_w2c),
                "f_imgseq": features_batch,
            }
            
            # Run HMR4D prediction
            with torch.no_grad():
                pred = self.hmr4d_model.predict(data, static_cam=True)
                pred = detach_to_cpu(pred)
            
            return pred
            
        except Exception as e:
            Log.warning(f"HMR4D inference failed: {e}")
            import traceback
            traceback.print_exc()
            return None
            
    def render_results(self, frame, vitpose=None, hmr4d_result=None):
        """Render all available results on frame"""
        display_frame = frame.copy()
        
        # Draw 2D pose if available
        if vitpose is not None:
            keypoints = vitpose.cpu().numpy() if torch.is_tensor(vitpose) else vitpose
            
            # COCO skeleton connections
            skeleton_connections = [
                (0, 1), (0, 2), (1, 3), (2, 4),  # Head
                (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
                (5, 11), (6, 12), (11, 12),  # Torso
                (11, 13), (13, 15), (12, 14), (14, 16)  # Legs
            ]
            
            # Draw keypoints
            for i, point in enumerate(keypoints):
                if len(point) >= 2:
                    x, y = point[:2]
                    conf = point[2] if len(point) > 2 else 1.0
                    if conf > 0.3:
                        cv2.circle(display_frame, (int(x), int(y)), 3, (255, 0, 0), -1)
            
            # Draw connections
            for (i, j) in skeleton_connections:
                if i < len(keypoints) and j < len(keypoints):
                    conf_i = keypoints[i][2] if len(keypoints[i]) > 2 else 1.0
                    conf_j = keypoints[j][2] if len(keypoints[j]) > 2 else 1.0
                    if conf_i > 0.3 and conf_j > 0.3:
                        pt1 = (int(keypoints[i][0]), int(keypoints[i][1]))
                        pt2 = (int(keypoints[j][0]), int(keypoints[j][1]))
                        cv2.line(display_frame, pt1, pt2, (0, 255, 255), 2)
        
        # Render 3D mesh if available
        if hmr4d_result is not None:
            try:
                # Get SMPL vertices - use the latest frame (last in window)
                smplx_out = self.smplx(**to_cuda(hmr4d_result["smpl_params_incam"]))
                pred_verts = torch.stack([torch.matmul(self.smplx2smpl, v_) for v_ in smplx_out.vertices])
                
                # Use latest frame result
                verts_incam = pred_verts[-1].cuda()
                
                # Render based on visualization mode
                if self.visualization_mode == 'incam' or self.visualization_mode == 'both':
                    display_frame = self.renderer_incam.render_mesh(verts_incam, display_frame, [0.8, 0.8, 0.8])
                    
                if self.visualization_mode == 'global' or self.visualization_mode == 'both':
                    # Prepare global view
                    verts_glob = self.move_to_start_point_face_z(pred_verts[[-1]])
                    global_R, global_T, global_lights = get_global_cameras_static(
                        verts_glob.cpu(),
                        beta=2.0,
                        cam_height_degree=20,
                        target_center_height=1.0,
                    )
                    
                    # Set ground
                    joints_glob = einsum(self.J_regressor, verts_glob, "j v, l v i -> l j i")
                    scale, cx, cz = get_ground_params_from_points(joints_glob[:, 0], verts_glob)
                    self.renderer_global.set_ground(scale * 1.5, cx, cz)
                    
                    # Render global view
                    cameras = self.renderer_global.create_camera(global_R[0], global_T[0])
                    color = torch.ones(3).float().cuda() * 0.8
                    global_frame = self.renderer_global.render_with_ground(
                        verts_glob, color[None], cameras, global_lights
                    )
                    
                    # Combine views
                    if self.visualization_mode == 'both':
                        display_frame = np.hstack([display_frame, global_frame])
                    else:
                        display_frame = global_frame
                        
            except Exception as e:
                Log.warning(f"3D rendering failed: {e}")
                
        return display_frame
            
    def move_to_start_point_face_z(self, verts):
        """Move vertices to origin and face -Z direction"""
        verts = verts.clone()
        offset = einsum(self.J_regressor, verts[0], "j v, v i -> j i")[0]
        offset[1] = verts[:, :, [1]].min()
        verts = verts - offset
        T_ay2ayfz = compute_T_ayfz2ay(einsum(self.J_regressor, verts[[0]], "j v, l v i -> l j i"), inverse=True)
        verts = apply_T_on_points(verts, T_ay2ayfz)
        return verts
                
    def run(self):
        """Main loop for real-time processing"""
        Log.info("Starting real-time HMR4D processing...")
        Log.info(f"Using sliding window of {self.window_size} frames")
        Log.info("Press 'q' to quit, 's' to save screenshot")
        
        # Video writer for saving output
        video_writer = None
        if self.save_output and self.output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_width = self.width * 2 if self.visualization_mode == 'both' else self.width
            video_writer = cv2.VideoWriter(
                str(self.output_path),
                fourcc, self.fps, (out_width, self.height)
            )
        
        # FPS calculation
        fps_counter = deque(maxlen=30)
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    Log.warning("Failed to read frame from camera")
                    break
                    
                start_time = time.time()
                
                # Track person in frame
                bbx_xyxy = self.tracker.track_frame(frame)
                
                # Add to sliding window
                self.sliding_processor.add_frame(frame, bbx_xyxy)
                
                # Process window if ready
                if self.sliding_processor.should_process():
                    vitpose, features = self.sliding_processor.process_current_window()
                    if vitpose is not None:
                        self.last_vitpose = vitpose
                        
                    # Run HMR4D periodically
                    current_time = time.time()
                    if current_time - self.last_hmr4d_update > self.hmr4d_update_interval:
                        if len(self.sliding_processor.feature_window) >= self.min_frames:
                            Log.info(f"Running HMR4D on {len(self.sliding_processor.feature_window)} frames...")
                            hmr4d_result = self.run_hmr4d_on_window()
                            if hmr4d_result is not None:
                                self.last_hmr4d_result = hmr4d_result
                                self.last_hmr4d_update = current_time
                
                # Render frame with all available results
                display_frame = frame.copy()
                
                # Draw bounding box
                if bbx_xyxy is not None:
                    x1, y1, x2, y2 = bbx_xyxy.cpu().numpy().astype(int)
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Render 2D pose and/or 3D mesh
                display_frame = self.render_results(
                    display_frame, 
                    vitpose=self.last_vitpose,
                    hmr4d_result=self.last_hmr4d_result
                )
                
                # Add status text
                fps = 1.0 / (time.time() - start_time) if (time.time() - start_time) > 0 else 0
                fps_counter.append(fps)
                avg_fps = np.mean(fps_counter) if len(fps_counter) > 0 else 0
                
                # Status overlay
                cv2.putText(display_frame, f"FPS: {avg_fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(display_frame, f"Frame: {self.frame_count}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Window status
                window_status = f"Window: {len(self.sliding_processor.frame_window)}/{self.window_size}"
                cv2.putText(display_frame, window_status, (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Feature status
                if self.last_vitpose is not None:
                    cv2.putText(display_frame, "2D Pose: ACTIVE", (10, 120),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                if self.last_hmr4d_result is not None:
                    cv2.putText(display_frame, "3D Mesh: ACTIVE", (10, 150),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Display
                cv2.imshow("HMR4D Real-time", display_frame)
                
                # Save video
                if video_writer:
                    video_writer.write(display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    screenshot_path = f"screenshot_{self.frame_count}.jpg"
                    cv2.imwrite(screenshot_path, display_frame)
                    Log.info(f"Screenshot saved to {screenshot_path}")
                
                self.frame_count += 1
                
        except KeyboardInterrupt:
            Log.info("Processing interrupted by user")
            
        finally:
            # Cleanup
            self.cap.release()
            if video_writer:
                video_writer.release()
            cv2.destroyAllWindows()
            
            Log.info("Real-time processing stopped")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Real-time HMR4D Camera Stream Processor")
    
    # Camera settings
    parser.add_argument("--camera_id", type=int, default=0,
                       help="Camera ID (0 for default)")
    parser.add_argument("--width", type=int, default=None,
                       help="Override camera width")
    parser.add_argument("--height", type=int, default=None,
                       help="Override camera height")
    
    # Mode selection
    parser.add_argument("--simple", action="store_true",
                       help="Use simple mode (2D tracking and pose only, no 3D)")
    
    # Processing settings
    parser.add_argument("--window_size", type=int, default=20,
                       help="Sliding window size (frames to keep in history)")
    parser.add_argument("--min_frames", type=int, default=5,
                       help="Minimum frames to start processing")
    parser.add_argument("--f_mm", type=int, default=24,
                       help="Focal length in mm")
    
    # Visualization settings
    parser.add_argument("--viz_mode", type=str, default="both",
                       choices=["incam", "global", "both"],
                       help="Visualization mode (for full mode only)")
    
    # Output settings
    parser.add_argument("--save", action="store_true",
                       help="Save output video")
    parser.add_argument("--output", type=str, default="output_realtime.mp4",
                       help="Output video path")
    
    args = parser.parse_args()
    
    if args.simple:
        # Run simple mode - 2D tracking and pose only
        processor = SimpleRealtimeProcessor(
            camera_id=args.camera_id,
            window_size=args.window_size
        )
        processor.run()
    else:
        # Run full HMR4D processor
        processor = RealtimeHMR4DProcessor(
            camera_id=args.camera_id,
            window_size=args.window_size,
            min_frames=args.min_frames,
            f_mm=args.f_mm,
            visualization_mode=args.viz_mode,
            width=args.width,
            height=args.height,
            save_output=args.save,
            output_path=args.output if args.save else None
        )
        processor.run()


if __name__ == "__main__":
    main()