"""
Pytest test suite for PosturePredictor class
Designed to run on Google Colab
"""

import pytest
import numpy as np
import cv2
import os
import tempfile
from unittest.mock import Mock, patch, MagicMock, mock_open
import sys

# Import the module to test
from predict import PosturePredictor


class TestPosturePredictor:
    """Test suite for PosturePredictor class"""
    
    @pytest.fixture
    def mock_model(self):
        """Create a mock TensorFlow model"""
        model = Mock()
        # Mock predict to return a valid prediction array
        model.predict = Mock(return_value=np.array([[0.7, 0.3]]))  # [Arm_Raise, Squats]
        return model
    
    @pytest.fixture
    def mock_pose_landmarks(self):
        """Create mock MediaPipe pose landmarks"""
        landmarks = []
        
        # Create mock landmark objects for all required points
        landmark_indices = {
            'LEFT_SHOULDER': 11,
            'LEFT_ELBOW': 13,
            'LEFT_WRIST': 15,
            'RIGHT_SHOULDER': 12,
            'RIGHT_ELBOW': 14,
            'RIGHT_WRIST': 16,
            'LEFT_HIP': 23,
            'LEFT_KNEE': 25,
            'LEFT_ANKLE': 27,
            'RIGHT_HIP': 24,
            'RIGHT_KNEE': 26,
            'RIGHT_ANKLE': 28,
        }
        
        # Initialize all landmarks
        for i in range(33):
            landmark = Mock()
            landmark.x = 0.5
            landmark.y = 0.5
            landmark.z = 0.0
            landmarks.append(landmark)
        
        # Set specific landmark positions for Arm_Raise (straight arms)
        # Left arm: shoulder -> elbow -> wrist (straight line, angle ~180)
        landmarks[11].x, landmarks[11].y = 0.4, 0.3  # LEFT_SHOULDER
        landmarks[13].x, landmarks[13].y = 0.4, 0.5  # LEFT_ELBOW
        landmarks[15].x, landmarks[15].y = 0.4, 0.7  # LEFT_WRIST
        
        # Right arm: shoulder -> elbow -> wrist (straight line, angle ~180)
        landmarks[12].x, landmarks[12].y = 0.6, 0.3  # RIGHT_SHOULDER
        landmarks[14].x, landmarks[14].y = 0.6, 0.5  # RIGHT_ELBOW
        landmarks[16].x, landmarks[16].y = 0.6, 0.7  # RIGHT_WRIST
        
        # Set positions for Squats (bent knees)
        landmarks[23].x, landmarks[23].y = 0.45, 0.6  # LEFT_HIP
        landmarks[25].x, landmarks[25].y = 0.45, 0.75  # LEFT_KNEE (bent)
        landmarks[27].x, landmarks[27].y = 0.45, 0.9   # LEFT_ANKLE
        
        landmarks[24].x, landmarks[24].y = 0.55, 0.6  # RIGHT_HIP
        landmarks[26].x, landmarks[26].y = 0.55, 0.75  # RIGHT_KNEE (bent)
        landmarks[28].x, landmarks[28].y = 0.55, 0.9   # RIGHT_ANKLE
        
        return landmarks
    
    @pytest.fixture
    def mock_pose_results_with_landmarks(self, mock_pose_landmarks):
        """Create mock MediaPipe pose results with landmarks"""
        results = Mock()
        results.pose_landmarks = Mock()
        results.pose_landmarks.landmark = mock_pose_landmarks
        return results
    
    @pytest.fixture
    def mock_pose_results_no_landmarks(self):
        """Create mock MediaPipe pose results without landmarks"""
        results = Mock()
        results.pose_landmarks = None
        return results
    
    @pytest.fixture
    def mock_pose_processor(self, mock_pose_results_with_landmarks):
        """Create a mock MediaPipe pose processor"""
        pose = Mock()
        pose.process = Mock(return_value=mock_pose_results_with_landmarks)
        return pose
    
    @pytest.fixture
    def test_image(self):
        """Create a test image file"""
        # Create a simple test image
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img.fill(128)  # Gray image
        
        # Create temporary file
        fd, path = tempfile.mkstemp(suffix='.jpg')
        os.close(fd)
        cv2.imwrite(path, img)
        
        yield path
        
        # Cleanup
        if os.path.exists(path):
            os.remove(path)
    
    @pytest.fixture
    def test_video(self):
        """Create a test video file"""
        # Create a simple test video
        fd, path = tempfile.mkstemp(suffix='.mp4')
        os.close(fd)
        
        # Create video with a few frames
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(path, fourcc, 10.0, (640, 480))
        
        for i in range(30):  # 30 frames
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame.fill(128)
            out.write(frame)
        out.release()
        
        yield path
        
        # Cleanup
        if os.path.exists(path):
            os.remove(path)
    
    @pytest.fixture
    def class_names_file(self):
        """Create a temporary class names file"""
        fd, path = tempfile.mkstemp(suffix='.txt')
        os.close(fd)
        
        with open(path, 'w') as f:
            f.write('Arm_Raise\n')
            f.write('Squats\n')
        
        yield path
        
        # Cleanup
        if os.path.exists(path):
            os.remove(path)
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    def test_init_with_default_classes(self, mock_mp_pose, mock_load_model, mock_model, mock_pose_processor):
        """Test initialization with default class names"""
        mock_load_model.return_value = mock_model
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        predictor = PosturePredictor('dummy_model.keras')
        
        assert predictor.model == mock_model
        assert predictor.class_names == ['Arm_Raise', 'Squats']
        assert predictor.pose == mock_pose_processor
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    def test_init_with_class_names_file(self, mock_mp_pose, mock_load_model, mock_model, 
                                        mock_pose_processor, class_names_file):
        """Test initialization with class names file"""
        mock_load_model.return_value = mock_model
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        predictor = PosturePredictor('dummy_model.keras', class_names_file)
        
        assert predictor.model == mock_model
        assert predictor.class_names == ['Arm_Raise', 'Squats']
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    def test_preprocess_frame(self, mock_mp_pose, mock_load_model, mock_model, mock_pose_processor):
        """Test frame preprocessing"""
        mock_load_model.return_value = mock_model
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        predictor = PosturePredictor('dummy_model.keras')
        
        # Create a test frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        processed = predictor.preprocess_frame(frame)
        
        assert processed.shape == (1, 224, 224, 3)
        assert processed.dtype == np.float32
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    def test_check_if_human_with_landmarks(self, mock_mp_pose, mock_load_model, mock_model, 
                                          mock_pose_processor, mock_pose_results_with_landmarks):
        """Test human detection when landmarks are present"""
        mock_load_model.return_value = mock_model
        mock_pose_processor.process.return_value = mock_pose_results_with_landmarks
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        predictor = PosturePredictor('dummy_model.keras')
        
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = predictor.check_if_human(frame)
        
        assert result is True
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    def test_check_if_human_no_landmarks(self, mock_mp_pose, mock_load_model, mock_model, 
                                        mock_pose_processor, mock_pose_results_no_landmarks):
        """Test human detection when no landmarks are present"""
        mock_load_model.return_value = mock_model
        mock_pose_processor.process.return_value = mock_pose_results_no_landmarks
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        predictor = PosturePredictor('dummy_model.keras')
        
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = predictor.check_if_human(frame)
        
        assert result is False
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    def test_get_angle(self, mock_mp_pose, mock_load_model, mock_model, mock_pose_processor):
        """Test angle calculation between three points"""
        mock_load_model.return_value = mock_model
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        predictor = PosturePredictor('dummy_model.keras')
        
        # Create three points forming a right angle
        a = Mock()
        a.x, a.y = 0.0, 0.0
        b = Mock()
        b.x, b.y = 0.0, 1.0
        c = Mock()
        c.x, c.y = 1.0, 1.0
        
        angle = predictor.get_angle(a, b, c)
        
        # Should be approximately 90 degrees
        assert 85 <= angle <= 95
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    def test_detect_posture_rule_based_arm_raise(self, mock_mp_pose, mock_load_model, mock_model, 
                                                 mock_pose_processor, mock_pose_landmarks):
        """Test rule-based detection for Arm_Raise posture"""
        mock_load_model.return_value = mock_model
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        # Create landmarks with straight arms (angle > 140)
        landmarks = mock_pose_landmarks
        # Left arm straight
        landmarks[11].x, landmarks[11].y = 0.4, 0.2  # LEFT_SHOULDER
        landmarks[13].x, landmarks[13].y = 0.4, 0.5  # LEFT_ELBOW
        landmarks[15].x, landmarks[15].y = 0.4, 0.8  # LEFT_WRIST
        
        # Right arm straight
        landmarks[12].x, landmarks[12].y = 0.6, 0.2  # RIGHT_SHOULDER
        landmarks[14].x, landmarks[14].y = 0.6, 0.5  # RIGHT_ELBOW
        landmarks[16].x, landmarks[16].y = 0.6, 0.8  # RIGHT_WRIST
        
        predictor = PosturePredictor('dummy_model.keras')
        
        posture = predictor.detect_posture_rule_based(landmarks)
        
        assert posture == "Arm_Raise"
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    def test_detect_posture_rule_based_squats(self, mock_mp_pose, mock_load_model, mock_model, 
                                              mock_pose_processor, mock_pose_landmarks):
        """Test rule-based detection for Squats posture"""
        mock_load_model.return_value = mock_model
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        # Create landmarks with bent knees (angle between 60-130)
        landmarks = mock_pose_landmarks
        # Left knee bent - create an angle around 90 degrees
        landmarks[23].x, landmarks[23].y = 0.45, 0.4  # LEFT_HIP
        landmarks[25].x, landmarks[25].y = 0.45, 0.6  # LEFT_KNEE (bent forward)
        landmarks[27].x, landmarks[27].y = 0.5, 0.8  # LEFT_ANKLE (forward of knee)
        
        # Right knee bent
        landmarks[24].x, landmarks[24].y = 0.55, 0.4  # RIGHT_HIP
        landmarks[26].x, landmarks[26].y = 0.55, 0.6  # RIGHT_KNEE (bent forward)
        landmarks[28].x, landmarks[28].y = 0.5, 0.8   # RIGHT_ANKLE (forward of knee)
        
        # Hip lower than shoulder (for squats, hip should be lower)
        landmarks[11].y = 0.2  # LEFT_SHOULDER (higher)
        landmarks[12].y = 0.2  # RIGHT_SHOULDER (higher)
        
        predictor = PosturePredictor('dummy_model.keras')
        
        posture = predictor.detect_posture_rule_based(landmarks)
        
        assert posture == "Squats"
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    def test_check_posture_correctness_arm_raise(self, mock_mp_pose, mock_load_model, mock_model, 
                                                 mock_pose_processor, mock_pose_landmarks):
        """Test posture correctness check for Arm_Raise"""
        mock_load_model.return_value = mock_model
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        landmarks = mock_pose_landmarks
        # Straight arms
        landmarks[11].x, landmarks[11].y = 0.4, 0.2  # LEFT_SHOULDER
        landmarks[13].x, landmarks[13].y = 0.4, 0.5  # LEFT_ELBOW
        landmarks[15].x, landmarks[15].y = 0.4, 0.8  # LEFT_WRIST
        
        landmarks[12].x, landmarks[12].y = 0.6, 0.2  # RIGHT_SHOULDER
        landmarks[14].x, landmarks[14].y = 0.6, 0.5  # RIGHT_ELBOW
        landmarks[16].x, landmarks[16].y = 0.6, 0.8  # RIGHT_WRIST
        
        predictor = PosturePredictor('dummy_model.keras')
        
        result = predictor.check_posture_correctness("Arm_Raise", landmarks)
        
        assert result is True
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    def test_check_posture_correctness_squats(self, mock_mp_pose, mock_load_model, mock_model, 
                                              mock_pose_processor, mock_pose_landmarks):
        """Test posture correctness check for Squats"""
        mock_load_model.return_value = mock_model
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        landmarks = mock_pose_landmarks
        # Bent knees - create an angle around 90 degrees
        landmarks[23].x, landmarks[23].y = 0.45, 0.4  # LEFT_HIP
        landmarks[25].x, landmarks[25].y = 0.45, 0.6  # LEFT_KNEE (bent forward)
        landmarks[27].x, landmarks[27].y = 0.5, 0.8   # LEFT_ANKLE (forward of knee)
        
        landmarks[24].x, landmarks[24].y = 0.55, 0.4  # RIGHT_HIP
        landmarks[26].x, landmarks[26].y = 0.55, 0.6  # RIGHT_KNEE (bent forward)
        landmarks[28].x, landmarks[28].y = 0.5, 0.8   # RIGHT_ANKLE (forward of knee)
        
        # Hip lower than shoulder (for squats, hip should be lower)
        landmarks[11].y = 0.2  # LEFT_SHOULDER (higher)
        landmarks[12].y = 0.2  # RIGHT_SHOULDER (higher)
        
        predictor = PosturePredictor('dummy_model.keras')
        
        result = predictor.check_posture_correctness("Squats", landmarks)
        
        assert result is True
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    @patch('predict.cv2.VideoCapture')
    def test_analyze_video(self, mock_video_capture, mock_mp_pose, mock_load_model, 
                          mock_model, mock_pose_processor, mock_pose_results_with_landmarks, 
                          test_video):
        """Test video analysis"""
        mock_load_model.return_value = mock_model
        mock_pose_processor.process.return_value = mock_pose_results_with_landmarks
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        # Mock video capture
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.side_effect = [
            (True, np.zeros((480, 640, 3), dtype=np.uint8)) for _ in range(30)
        ] + [(False, None)]  # End of video
        mock_cap.get.return_value = 10.0  # FPS
        mock_video_capture.return_value = mock_cap
        
        predictor = PosturePredictor('dummy_model.keras')
        
        # Should not raise an exception
        predictor.analyze_video(test_video, show_video=False, save_output=None)
        
        mock_cap.release.assert_called_once()
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    @patch('predict.cv2.imread')
    def test_analyze_image(self, mock_imread, mock_mp_pose, mock_load_model, 
                          mock_model, mock_pose_processor, mock_pose_results_with_landmarks, 
                          test_image):
        """Test image analysis"""
        mock_load_model.return_value = mock_model
        mock_pose_processor.process.return_value = mock_pose_results_with_landmarks
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        # Mock image reading
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_imread.return_value = test_frame
        
        predictor = PosturePredictor('dummy_model.keras')
        
        # Should not raise an exception
        predictor.analyze_image(test_image, show_result=False, save_output=None)
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    @patch('predict.cv2.imread')
    def test_analyze_image_no_human(self, mock_imread, mock_mp_pose, mock_load_model, 
                                   mock_model, mock_pose_processor, mock_pose_results_no_landmarks, 
                                   test_image):
        """Test image analysis when no human is detected"""
        mock_load_model.return_value = mock_model
        mock_pose_processor.process.return_value = mock_pose_results_no_landmarks
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_imread.return_value = test_frame
        
        predictor = PosturePredictor('dummy_model.keras')
        
        # Should not raise an exception
        predictor.analyze_image(test_image, show_result=False, save_output=None)
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    @patch('predict.cv2.imread')
    def test_analyze_image_invalid_path(self, mock_imread, mock_mp_pose, mock_load_model, 
                                       mock_model, mock_pose_processor):
        """Test image analysis with invalid image path"""
        mock_load_model.return_value = mock_model
        mock_mp_pose.Pose.return_value = mock_pose_processor
        mock_imread.return_value = None
        
        predictor = PosturePredictor('dummy_model.keras')
        
        with pytest.raises(ValueError, match="Cannot read image"):
            predictor.analyze_image('invalid_path.jpg', show_result=False)
    
    @patch('predict.tf.keras.models.load_model')
    @patch('predict.mp.solutions.pose')
    @patch('predict.cv2.VideoCapture')
    def test_analyze_video_invalid_path(self, mock_video_capture, mock_mp_pose, mock_load_model, 
                                       mock_model, mock_pose_processor):
        """Test video analysis with invalid video path"""
        mock_load_model.return_value = mock_model
        mock_mp_pose.Pose.return_value = mock_pose_processor
        
        mock_cap = Mock()
        mock_cap.isOpened.return_value = False
        mock_video_capture.return_value = mock_cap
        
        predictor = PosturePredictor('dummy_model.keras')
        
        with pytest.raises(ValueError, match="Cannot open video"):
            predictor.analyze_video('invalid_path.mp4', show_video=False)


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])

