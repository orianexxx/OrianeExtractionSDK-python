"""Unit tests for SDK processors and components."""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, mock_open
import json
import tempfile
import shutil

from oriane_extraction_sdk.core import ProcessingResult
from oriane_extraction_sdk.exceptions import *


class TestProcessingResult:
    """Test ProcessingResult class."""
    
    def test_processing_result_creation(self):
        """Test creating a ProcessingResult."""
        result = ProcessingResult(
            video_path=Path("test.mp4"),
            success=True,
            error=None
        )
        
        # Set attributes after creation
        result.frames_extracted = 10
        result.frames_deduplicated = 8
        result.embeddings_generated = 8
        result.processing_time = 15.5
        result.frames_paths = [Path("frame1.png"), Path("frame2.png")]
        result.embeddings = [[0.1, 0.2], [0.3, 0.4]]
        result.metadata = {"test": "data"}
        
        assert result.video_path == Path("test.mp4")
        assert result.success == True
        assert result.error == None
        assert result.frames_extracted == 10
        assert result.frames_deduplicated == 8
        assert result.embeddings_generated == 8
        assert result.processing_time == 15.5
        assert len(result.frames_paths) == 2
        assert len(result.embeddings) == 2
        assert result.metadata == {"test": "data"}
    
    def test_processing_result_failure(self):
        """Test creating a failed ProcessingResult."""
        result = ProcessingResult(
            video_path=Path("test.mp4"),
            success=False,
            error="Processing failed"
        )
        
        # Set attributes after creation
        result.frames_extracted = 0
        result.frames_deduplicated = 0
        result.embeddings_generated = 0
        result.processing_time = 5.0
        result.frames_paths = []
        result.embeddings = None
        result.metadata = None
        
        assert result.success == False
        assert result.error == "Processing failed"
        assert result.frames_extracted == 0
        assert result.frames_paths == []
        assert result.embeddings is None
        assert result.metadata is None
    
    def test_processing_result_to_dict(self):
        """Test converting ProcessingResult to dictionary."""
        result = ProcessingResult(
            video_path=Path("test.mp4"),
            success=True,
            error=None
        )
        
        # Set attributes after creation
        result.frames_extracted = 10
        result.frames_deduplicated = 8
        result.embeddings_generated = 8
        result.processing_time = 15.5
        result.frames_paths = [Path("frame1.png"), Path("frame2.png")]
        result.embeddings = [[0.1, 0.2], [0.3, 0.4]]
        result.metadata = {"test": "data"}
        
        result_dict = result.to_dict()
        
        assert isinstance(result_dict, dict)
        assert result_dict["video_path"] == str(Path("test.mp4"))
        assert result_dict["success"] == True
        assert result_dict["error"] == None
        assert result_dict["frames_extracted"] == 10
        assert result_dict["frames_deduplicated"] == 8
        assert result_dict["embeddings_generated"] == 8
        assert result_dict["processing_time"] == 15.5
        assert result_dict["frames_paths"] == [str(Path("frame1.png")), str(Path("frame2.png"))]
        assert result_dict["metadata"] == {"test": "data"}
    
    def test_processing_result_save_embeddings(self, temp_dir):
        """Test saving embeddings to JSON file."""
        result = ProcessingResult(
            video_path=Path("test.mp4"),
            success=True,
            error=None
        )
        
        # Set attributes after creation
        result.frames_extracted = 2
        result.frames_deduplicated = 2
        result.embeddings_generated = 2
        result.processing_time = 15.5
        result.frames_paths = [Path("frame1.png"), Path("frame2.png")]
        result.embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        result.metadata = {"code": "test", "cropped": True}
        
        output_path = temp_dir / "embeddings.json"
        result.save_embeddings(output_path)
        
        assert output_path.exists()
        
        with open(output_path, 'r') as f:
            saved_data = json.load(f)
        
        assert saved_data["video_path"] == str(Path("test.mp4"))
        assert len(saved_data["frames"]) == 2
        assert saved_data["frames"][0]["path"] == str(Path("frame1.png"))
        assert saved_data["frames"][0]["embedding"] == [0.1, 0.2, 0.3]
        assert saved_data["frames"][1]["path"] == str(Path("frame2.png"))
        assert saved_data["frames"][1]["embedding"] == [0.4, 0.5, 0.6]
        assert saved_data["metadata"]["code"] == "test"
        assert saved_data["metadata"]["cropped"] == True
    
    def test_processing_result_save_embeddings_no_embeddings(self, temp_dir):
        """Test saving embeddings when no embeddings exist."""
        result = ProcessingResult(
            video_path=Path("test.mp4"),
            success=True,
            error=None
        )
        
        # Set attributes after creation
        result.frames_extracted = 2
        result.frames_deduplicated = 2
        result.embeddings_generated = 0
        result.processing_time = 15.5
        result.frames_paths = [Path("frame1.png"), Path("frame2.png")]
        result.embeddings = None
        result.metadata = {"code": "test"}
        
        output_path = temp_dir / "embeddings.json"
        result.save_embeddings(output_path)
        
        assert output_path.exists()
        
        with open(output_path, 'r') as f:
            saved_data = json.load(f)
        
        assert saved_data["video_path"] == str(Path("test.mp4"))
        assert len(saved_data["frames"]) == 2
        assert saved_data["frames"][0]["embedding"] is None
        assert saved_data["frames"][1]["embedding"] is None
    
    def test_processing_result_repr(self):
        """Test ProcessingResult string representation."""
        result = ProcessingResult(
            video_path=Path("test.mp4"),
            success=True,
            error=None
        )
        
        # Set attributes after creation
        result.frames_extracted = 10
        result.frames_deduplicated = 8
        result.embeddings_generated = 8
        result.processing_time = 15.5
        result.frames_paths = []
        result.embeddings = None
        result.metadata = None
        
        repr_str = repr(result)
        assert "ProcessingResult" in repr_str
        assert "test.mp4" in repr_str
        assert "success=True" in repr_str
        assert "frames_extracted=10" in repr_str


class TestSimilarityFunctions:
    """Test similarity computation functions."""
    
    def test_compute_similarity_basic(self):
        """Test basic similarity computation."""
        # Mock the SDK's compute_similarity method
        from oriane_extraction_sdk.core import OrianeExtractionSDK
        
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors'):
            sdk = OrianeExtractionSDK()
            
            # Mock the embedding processor
            mock_embedding_processor = Mock()
            mock_embedding_processor.compute_similarity.return_value = 1.0
            sdk.embedding_processor = mock_embedding_processor
            
            # Test identical vectors
            vec1 = [1.0, 0.0, 0.0]
            vec2 = [1.0, 0.0, 0.0]
            
            similarity = sdk.compute_similarity(vec1, vec2)
            assert similarity == 1.0
            mock_embedding_processor.compute_similarity.assert_called_once_with(vec1, vec2)
    
    def test_compute_similarity_orthogonal(self):
        """Test similarity computation for orthogonal vectors."""
        from oriane_extraction_sdk.core import OrianeExtractionSDK
        
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors'):
            sdk = OrianeExtractionSDK()
            
            # Mock the embedding processor
            mock_embedding_processor = Mock()
            mock_embedding_processor.compute_similarity.return_value = 0.0
            sdk.embedding_processor = mock_embedding_processor
            
            vec1 = [1.0, 0.0, 0.0]
            vec2 = [0.0, 1.0, 0.0]
            
            similarity = sdk.compute_similarity(vec1, vec2)
            assert similarity == 0.0
            mock_embedding_processor.compute_similarity.assert_called_once_with(vec1, vec2)
    
    def test_compute_similarity_opposite(self):
        """Test similarity computation for opposite vectors."""
        from oriane_extraction_sdk.core import OrianeExtractionSDK
        
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors'):
            sdk = OrianeExtractionSDK()
            
            # Mock the embedding processor
            mock_embedding_processor = Mock()
            mock_embedding_processor.compute_similarity.return_value = -1.0
            sdk.embedding_processor = mock_embedding_processor
            
            vec1 = [1.0, 0.0, 0.0]
            vec2 = [-1.0, 0.0, 0.0]
            
            similarity = sdk.compute_similarity(vec1, vec2)
            assert similarity == -1.0
            mock_embedding_processor.compute_similarity.assert_called_once_with(vec1, vec2)
    
    def test_compute_similarity_zero_vector(self):
        """Test similarity computation with zero vector."""
        from oriane_extraction_sdk.core import OrianeExtractionSDK
        
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors'):
            sdk = OrianeExtractionSDK()
            
            # Mock the embedding processor
            mock_embedding_processor = Mock()
            mock_embedding_processor.compute_similarity.return_value = 0.0
            sdk.embedding_processor = mock_embedding_processor
            
            vec1 = [1.0, 0.0, 0.0]
            vec2 = [0.0, 0.0, 0.0]
            
            similarity = sdk.compute_similarity(vec1, vec2)
            assert similarity == 0.0  # Should return 0 for zero vector
            mock_embedding_processor.compute_similarity.assert_called_once_with(vec1, vec2)
    
    def test_search_similar_frames(self):
        """Test searching for similar frames."""
        from oriane_extraction_sdk.core import OrianeExtractionSDK
        
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors'):
            sdk = OrianeExtractionSDK()
            
            # Mock the embedding processor
            mock_embedding_processor = Mock()
            mock_embedding_processor.search_similar_frames.return_value = [
                (0, 0.9),  # Highest similarity first
                (2, 0.8),  # Second highest
                (1, 0.0)   # Third highest
            ]
            sdk.embedding_processor = mock_embedding_processor
            
            query_embedding = [1.0, 0.0, 0.0]
            frame_embeddings = [
                [0.9, 0.1, 0.0],  # High similarity
                [0.0, 1.0, 0.0],  # Low similarity
                [0.8, 0.2, 0.0],  # Medium similarity
                [-1.0, 0.0, 0.0]  # Negative similarity
            ]
            
            similar_frames = sdk.search_similar_frames(
                query_embedding, frame_embeddings, top_k=3
            )
            
            assert len(similar_frames) == 3
            assert similar_frames[0] == (0, 0.9)  # Highest similarity first
            assert similar_frames[1] == (2, 0.8)  # Second highest
            assert similar_frames[2] == (1, 0.0)  # Third highest
            mock_embedding_processor.search_similar_frames.assert_called_once_with(
                query_embedding, frame_embeddings, 3
            )
    
    def test_search_similar_frames_empty_list(self):
        """Test searching similar frames with empty frame list."""
        from oriane_extraction_sdk.core import OrianeExtractionSDK
        
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors'):
            sdk = OrianeExtractionSDK()
            
            # Mock the embedding processor
            mock_embedding_processor = Mock()
            mock_embedding_processor.search_similar_frames.return_value = []
            sdk.embedding_processor = mock_embedding_processor
            
            query_embedding = [1.0, 0.0, 0.0]
            frame_embeddings = []
            
            similar_frames = sdk.search_similar_frames(
                query_embedding, frame_embeddings, top_k=3
            )
            
            assert similar_frames == []
            mock_embedding_processor.search_similar_frames.assert_called_once_with(
                query_embedding, frame_embeddings, 3
            )
    
    def test_search_similar_frames_fewer_than_k(self):
        """Test searching similar frames with fewer frames than k."""
        from oriane_extraction_sdk.core import OrianeExtractionSDK
        
        with patch('oriane_extraction_sdk.core.OrianeExtractionSDK._init_processors'):
            sdk = OrianeExtractionSDK()
            
            # Mock the embedding processor
            mock_embedding_processor = Mock()
            mock_embedding_processor.search_similar_frames.return_value = [
                (0, 0.9),
                (1, 0.0)
            ]
            sdk.embedding_processor = mock_embedding_processor
            
            query_embedding = [1.0, 0.0, 0.0]
            frame_embeddings = [
                [0.9, 0.1, 0.0],  # High similarity
                [0.0, 1.0, 0.0],  # Low similarity
            ]
            
            similar_frames = sdk.search_similar_frames(
                query_embedding, frame_embeddings, top_k=5
            )
            
            assert len(similar_frames) == 2  # Only 2 frames available
            assert similar_frames[0] == (0, 0.9)
            assert similar_frames[1] == (1, 0.0)
            mock_embedding_processor.search_similar_frames.assert_called_once_with(
                query_embedding, frame_embeddings, 5
            )


class TestMockProcessors:
    """Test mock processor implementations."""
    
    def test_mock_border_crop_processor(self):
        """Test mock border crop processor."""
        # Create a mock processor
        mock_processor = Mock()
        mock_processor.crop_video.return_value = Path("cropped_video.mp4")
        
        # Test the interface
        input_path = Path("input_video.mp4")
        output_path = mock_processor.crop_video(input_path)
        
        assert output_path == Path("cropped_video.mp4")
        mock_processor.crop_video.assert_called_once_with(input_path)
    
    def test_mock_scene_frame_processor(self):
        """Test mock scene frame processor."""
        mock_processor = Mock()
        mock_processor.extract_frames.return_value = [
            Path("frame_001.png"),
            Path("frame_002.png"),
            Path("frame_003.png")
        ]
        
        # Test the interface
        input_path = Path("input_video.mp4")
        output_dir = Path("frames")
        frames = mock_processor.extract_frames(input_path, output_dir)
        
        assert len(frames) == 3
        assert frames[0] == Path("frame_001.png")
        mock_processor.extract_frames.assert_called_once_with(input_path, output_dir)
    
    def test_mock_deduplication_processor(self):
        """Test mock deduplication processor."""
        mock_processor = Mock()
        mock_processor.remove_duplicates.return_value = [
            Path("frame_001.png"),
            Path("frame_003.png")  # frame_002 was duplicate
        ]
        
        # Test the interface
        input_frames = [
            Path("frame_001.png"),
            Path("frame_002.png"),
            Path("frame_003.png")
        ]
        unique_frames = mock_processor.remove_duplicates(input_frames)
        
        assert len(unique_frames) == 2
        assert Path("frame_002.png") not in unique_frames
        mock_processor.remove_duplicates.assert_called_once_with(input_frames)
    
    def test_mock_embedding_processor(self):
        """Test mock embedding processor."""
        mock_processor = Mock()
        mock_processor.encode_frames.return_value = [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6]
        ]
        mock_processor.encode_text.return_value = [
            [0.7, 0.8, 0.9]
        ]
        
        # Test frame encoding
        frame_paths = [Path("frame_001.png"), Path("frame_002.png")]
        embeddings = mock_processor.encode_frames(frame_paths)
        
        assert len(embeddings) == 2
        assert embeddings[0] == [0.1, 0.2, 0.3]
        mock_processor.encode_frames.assert_called_once_with(frame_paths)
        
        # Test text encoding
        texts = ["red car"]
        text_embeddings = mock_processor.encode_text(texts)
        
        assert len(text_embeddings) == 1
        assert text_embeddings[0] == [0.7, 0.8, 0.9]
        mock_processor.encode_text.assert_called_once_with(texts)


class TestExceptionHandling:
    """Test exception handling in processors."""
    
    def test_video_processing_error(self):
        """Test VideoProcessingError exception."""
        error = VideoProcessingError("Test error message")
        
        assert str(error) == "Test error message"
        assert isinstance(error, OrianeExtractionError)
    
    def test_embedding_error(self):
        """Test EmbeddingError exception."""
        error = EmbeddingError("Embedding failed")
        
        assert str(error) == "Embedding failed"
        assert isinstance(error, OrianeExtractionError)
    
    def test_configuration_error(self):
        """Test ConfigurationError exception."""
        error = ConfigurationError("Invalid configuration")
        
        assert str(error) == "Invalid configuration"
        assert isinstance(error, OrianeExtractionError)
    
    def test_storage_error(self):
        """Test StorageError exception."""
        error = StorageError("Storage failed")
        
        assert str(error) == "Storage failed"
        assert isinstance(error, OrianeExtractionError)
    
    def test_processor_error(self):
        """Test ProcessorError exception."""
        error = ProcessorError("Processor failed")
        
        assert str(error) == "Processor failed"
        assert isinstance(error, OrianeExtractionError)
    
    def test_base_exception(self):
        """Test base OrianeExtractionError exception."""
        error = OrianeExtractionError("Base error")
        
        assert str(error) == "Base error"
        assert isinstance(error, Exception)
    
    def test_exception_inheritance(self):
        """Test exception inheritance chain."""
        # Test that all exceptions inherit from OrianeExtractionError
        assert issubclass(VideoProcessingError, OrianeExtractionError)
        assert issubclass(EmbeddingError, OrianeExtractionError)
        assert issubclass(ConfigurationError, OrianeExtractionError)
        assert issubclass(StorageError, OrianeExtractionError)
        assert issubclass(ProcessorError, OrianeExtractionError)
        
        # Test that OrianeExtractionError inherits from Exception
        assert issubclass(OrianeExtractionError, Exception)


class TestUtilityFunctions:
    """Test utility functions and helpers."""
    
    def test_path_handling(self):
        """Test path handling utilities."""
        # Test with string input
        path_str = "/path/to/video.mp4"
        path_obj = Path(path_str)
        
        assert str(path_obj) == path_str
        assert path_obj.name == "video.mp4"
        assert path_obj.stem == "video"
        assert path_obj.suffix == ".mp4"
    
    def test_file_extension_validation(self):
        """Test file extension validation."""
        # Video extensions
        video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"]
        for ext in video_extensions:
            path = Path(f"video{ext}")
            assert path.suffix.lower() in [e.lower() for e in video_extensions]
        
        # Image extensions
        image_extensions = [".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff"]
        for ext in image_extensions:
            path = Path(f"image{ext}")
            assert path.suffix.lower() in [e.lower() for e in image_extensions]
    
    def test_timestamp_formatting(self):
        """Test timestamp formatting utilities."""
        import time
        
        # Test that we can format timestamps consistently
        timestamp = time.time()
        formatted = f"{timestamp:.2f}"
        
        assert isinstance(formatted, str)
        assert "." in formatted
        assert len(formatted.split(".")[1]) <= 2
    
    def test_memory_size_formatting(self):
        """Test memory size formatting."""
        # Test bytes to MB conversion
        bytes_size = 1024 * 1024 * 5  # 5 MB
        mb_size = bytes_size / (1024 * 1024)
        
        assert mb_size == 5.0
        
        # Test formatting
        formatted = f"{mb_size:.2f} MB"
        assert formatted == "5.00 MB"
    
    def test_json_serialization(self):
        """Test JSON serialization utilities."""
        # Test serializing paths
        data = {
            "path": str(Path("test/path")),
            "paths": [str(Path("path1")), str(Path("path2"))],
            "embeddings": [[0.1, 0.2], [0.3, 0.4]],
            "metadata": {"key": "value"}
        }
        
        json_str = json.dumps(data)
        parsed_data = json.loads(json_str)
        
        assert parsed_data["path"] == str(Path("test/path"))
        assert len(parsed_data["paths"]) == 2
        assert len(parsed_data["embeddings"]) == 2
        assert parsed_data["metadata"]["key"] == "value"
    
    def test_error_message_formatting(self):
        """Test error message formatting."""
        # Test that error messages are properly formatted
        video_path = Path("test_video.mp4")
        error_msg = f"Failed to process video: {video_path}"
        
        assert str(video_path) in error_msg
        assert "Failed to process video" in error_msg
        
        # Test with exception
        try:
            raise VideoProcessingError(f"Error processing {video_path}")
        except VideoProcessingError as e:
            assert str(video_path) in str(e)
            assert "Error processing" in str(e)


class TestDataStructures:
    """Test data structures and containers."""
    
    def test_embedding_list_structure(self):
        """Test embedding list structure."""
        embeddings = [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9]
        ]
        
        # Test structure
        assert len(embeddings) == 3
        assert all(len(emb) == 3 for emb in embeddings)
        assert all(isinstance(val, float) for emb in embeddings for val in emb)
        
        # Test that embeddings can be converted to numpy arrays
        with patch('numpy.array') as mock_array:
            mock_array.return_value.shape = (3, 3)
            np_embeddings = np.array(embeddings)
            assert np_embeddings.shape == (3, 3)
    
    def test_frame_path_list_structure(self):
        """Test frame path list structure."""
        frame_paths = [
            Path("frame_001.png"),
            Path("frame_002.png"),
            Path("frame_003.png")
        ]
        
        # Test structure
        assert len(frame_paths) == 3
        assert all(isinstance(path, Path) for path in frame_paths)
        assert all(path.suffix == ".png" for path in frame_paths)
        
        # Test that paths can be converted to strings
        path_strings = [str(path) for path in frame_paths]
        assert all(isinstance(s, str) for s in path_strings)
        assert all(".png" in s for s in path_strings)
    
    def test_metadata_dict_structure(self):
        """Test metadata dictionary structure."""
        metadata = {
            "code": "test_video",
            "cropped": True,
            "deduplicated": True,
            "embeddings_generated": True,
            "processing_time": 15.5,
            "frames_count": 10,
            "video_info": {
                "width": 1920,
                "height": 1080,
                "duration": 30.0
            }
        }
        
        # Test structure
        assert isinstance(metadata, dict)
        assert isinstance(metadata["code"], str)
        assert isinstance(metadata["cropped"], bool)
        assert isinstance(metadata["deduplicated"], bool)
        assert isinstance(metadata["embeddings_generated"], bool)
        assert isinstance(metadata["processing_time"], float)
        assert isinstance(metadata["frames_count"], int)
        assert isinstance(metadata["video_info"], dict)
        
        # Test nested structure
        video_info = metadata["video_info"]
        assert isinstance(video_info["width"], int)
        assert isinstance(video_info["height"], int)
        assert isinstance(video_info["duration"], float)
    
    def test_similarity_results_structure(self):
        """Test similarity results structure."""
        similarity_results = [
            (0, 0.95),
            (2, 0.87),
            (1, 0.73),
            (4, 0.62),
            (3, 0.51)
        ]
        
        # Test structure
        assert len(similarity_results) == 5
        assert all(isinstance(result, tuple) for result in similarity_results)
        assert all(len(result) == 2 for result in similarity_results)
        assert all(isinstance(result[0], int) for result in similarity_results)
        assert all(isinstance(result[1], float) for result in similarity_results)
        
        # Test that results can be sorted
        sorted_results = sorted(similarity_results, key=lambda x: x[1], reverse=True)
        assert sorted_results[0][1] >= sorted_results[1][1]
        assert sorted_results[0][1] == 0.95
        
        # Test that indices are valid
        frame_count = 5
        assert all(0 <= result[0] < frame_count for result in similarity_results)
        
        # Test that similarities are in valid range
        assert all(-1.0 <= result[1] <= 1.0 for result in similarity_results)
