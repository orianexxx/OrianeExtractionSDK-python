"""
Storage processor for the OrianeExtractionSDK

This processor handles S3 operations, database operations, and vector storage.
"""

import boto3
import psycopg2
from pathlib import Path
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import tempfile
import json

from ..config import SDKConfig
from ..exceptions import StorageError
from ..utils import get_logger, profile_operation

logger = get_logger(__name__)


class StorageProcessor:
    """Processor for storage operations"""
    
    def __init__(self, config: SDKConfig):
        self.config = config
        self.s3_client = None
        self.db_connection = None
        self.qdrant_client = None
        self._init_clients()
    
    def _init_clients(self) -> None:
        """Initialize storage clients"""
        # Initialize S3 client
        if not self.config.skip_upload:
            self._init_s3_client()
        
        # Initialize database connection
        if not self.config.local_mode:
            self._init_db_connection()
        
        # Initialize Qdrant client
        self._init_qdrant_client()
    
    def _init_s3_client(self) -> None:
        """Initialize S3 client"""
        try:
            if self.config.aws_access_key_id and self.config.aws_secret_access_key:
                self.s3_client = boto3.client(
                    's3',
                    region_name=self.config.aws_region,
                    aws_access_key_id=self.config.aws_access_key_id,
                    aws_secret_access_key=self.config.aws_secret_access_key,
                    aws_session_token=self.config.aws_session_token
                )
            else:
                # Use default credentials (instance profile, etc.)
                self.s3_client = boto3.client('s3', region_name=self.config.aws_region)
            
            logger.info("✅ [storage] S3 client initialized")
            
        except Exception as e:
            logger.error(f"❌ [storage] Failed to initialize S3 client: {e}")
            raise StorageError(f"Failed to initialize S3 client: {e}")
    
    def _init_db_connection(self) -> None:
        """Initialize database connection"""
        try:
            self.db_connection = psycopg2.connect(
                host=self.config.db_host,
                port=self.config.db_port,
                dbname=self.config.db_name,
                user=self.config.db_user,
                password=self.config.db_password
            )
            self.db_connection.autocommit = True
            logger.info("✅ [storage] Database connection initialized")
            
        except Exception as e:
            logger.error(f"❌ [storage] Failed to initialize database connection: {e}")
            raise StorageError(f"Failed to initialize database connection: {e}")
    
    def _init_qdrant_client(self) -> None:
        """Initialize Qdrant client"""
        try:
            from qdrant_client import QdrantClient
            
            if self.config.qdrant_url:
                self.qdrant_client = QdrantClient(
                    url=self.config.qdrant_url,
                    api_key=self.config.qdrant_api_key
                )
                logger.info("✅ [storage] Qdrant client initialized")
            else:
                logger.warning("⚠️ [storage] Qdrant URL not configured, vector storage disabled")
                
        except ImportError:
            logger.warning("⚠️ [storage] qdrant-client not installed, vector storage disabled")
            self.qdrant_client = None
        except Exception as e:
            logger.error(f"❌ [storage] Failed to initialize Qdrant client: {e}")
            self.qdrant_client = None
    
    @profile_operation
    def download_video(self, platform: str, code: str, output_dir: Path) -> Path:
        """
        Download video from S3
        
        Args:
            platform: Platform identifier
            code: Video code
            output_dir: Directory to save video
            
        Returns:
            Path to downloaded video
        """
        if self.s3_client is None:
            raise StorageError("S3 client not initialized")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        local_path = output_dir / f"{code}.mp4"
        
        s3_key = f"{platform}/{code}/video.mp4"
        
        try:
            logger.info(f"📥 [storage] Downloading s3://{self.config.s3_videos_bucket}/{s3_key}")
            
            self.s3_client.download_file(
                self.config.s3_videos_bucket,
                s3_key,
                str(local_path)
            )
            
            logger.info(f"✅ [storage] Downloaded video to {local_path}")
            return local_path
            
        except Exception as e:
            logger.error(f"❌ [storage] Failed to download video: {e}")
            raise StorageError(f"Failed to download video {s3_key}: {e}")
    
    @profile_operation
    def upload_frames_async(self, frame_paths: List[Path], platform: str, code: str) -> None:
        """
        Upload frames to S3 asynchronously
        
        Args:
            frame_paths: List of frame paths to upload
            platform: Platform identifier
            code: Video code
        """
        if self.s3_client is None or self.config.skip_upload:
            logger.info("⏭️ [storage] Skipping frame upload")
            return
        
        if not frame_paths:
            return
        
        logger.info(f"📤 [storage] Starting async upload of {len(frame_paths)} frames")
        
        # Upload frames in parallel
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            futures = []
            
            for frame_path in frame_paths:
                if frame_path.exists():
                    s3_key = f"{platform}/{code}/{frame_path.name}"
                    future = executor.submit(self._upload_single_frame, frame_path, s3_key)
                    futures.append(future)
            
            # Wait for all uploads to complete
            successful_uploads = 0
            for future in as_completed(futures):
                try:
                    future.result()
                    successful_uploads += 1
                except Exception as e:
                    logger.warning(f"Frame upload failed: {e}")
        
        logger.info(f"✅ [storage] Uploaded {successful_uploads}/{len(frame_paths)} frames")
    
    def _upload_single_frame(self, frame_path: Path, s3_key: str) -> None:
        """Upload a single frame to S3"""
        try:
            self.s3_client.upload_file(
                str(frame_path),
                self.config.s3_frames_bucket,
                s3_key,
                ExtraArgs={'ContentType': 'image/png'}
            )
        except Exception as e:
            raise StorageError(f"Failed to upload frame {frame_path.name}: {e}")
    
    @profile_operation
    def store_embeddings(self, points: List[Dict[str, Any]]) -> None:
        """
        Store embeddings in vector database
        
        Args:
            points: List of points to store
        """
        if self.qdrant_client is None:
            logger.warning("⚠️ [storage] Qdrant client not available, skipping vector storage")
            return
        
        if not points:
            return
        
        try:
            from qdrant_client.models import Distance, VectorParams, PointStruct
            
            logger.info(f"📊 [storage] Storing {len(points)} embeddings in Qdrant")
            
            # Ensure collection exists
            self._ensure_qdrant_collection()
            
            # Convert points to Qdrant format
            qdrant_points = []
            for point in points:
                qdrant_point = PointStruct(
                    id=point["id"],
                    vector=point["vector"],
                    payload=point["payload"]
                )
                qdrant_points.append(qdrant_point)
            
            # Upsert points
            self.qdrant_client.upsert(
                collection_name=self.config.qdrant_collection,
                points=qdrant_points
            )
            
            logger.info(f"✅ [storage] Stored {len(points)} embeddings in Qdrant")
            
        except Exception as e:
            logger.error(f"❌ [storage] Failed to store embeddings: {e}")
            raise StorageError(f"Failed to store embeddings: {e}")
    
    def _ensure_qdrant_collection(self) -> None:
        """Ensure Qdrant collection exists"""
        try:
            from qdrant_client.models import Distance, VectorParams
            
            # Check if collection exists
            collections = self.qdrant_client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.config.qdrant_collection not in collection_names:
                logger.info(f"🔧 [storage] Creating Qdrant collection: {self.config.qdrant_collection}")
                
                # Create collection with default embedding dimension
                # This will be updated when the first point is inserted
                self.qdrant_client.create_collection(
                    collection_name=self.config.qdrant_collection,
                    vectors_config=VectorParams(
                        size=512,  # Default size, will be auto-updated
                        distance=Distance.COSINE
                    )
                )
                
        except Exception as e:
            logger.warning(f"Failed to ensure Qdrant collection: {e}")
    
    def search_similar_embeddings(
        self, 
        query_vector: List[float], 
        limit: int = 10, 
        score_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        Search for similar embeddings in vector database
        
        Args:
            query_vector: Query embedding vector
            limit: Maximum number of results
            score_threshold: Minimum similarity score threshold
            
        Returns:
            List of similar embeddings with metadata
        """
        if self.qdrant_client is None:
            logger.warning("⚠️ [storage] Qdrant client not available")
            return []
        
        try:
            results = self.qdrant_client.search(
                collection_name=self.config.qdrant_collection,
                query_vector=query_vector,
                limit=limit,
                score_threshold=score_threshold
            )
            
            # Convert to dictionaries
            similar_embeddings = []
            for result in results:
                similar_embeddings.append({
                    "id": result.id,
                    "score": result.score,
                    "payload": result.payload
                })
            
            return similar_embeddings
            
        except Exception as e:
            logger.error(f"❌ [storage] Failed to search embeddings: {e}")
            return []
    
    def mark_video_processed(self, code: str, cropped: bool, frame_count: int) -> None:
        """
        Mark video as processed in database
        
        Args:
            code: Video code
            cropped: Whether video was cropped
            frame_count: Number of frames extracted
        """
        if self.db_connection is None or self.config.local_mode:
            logger.info("⏭️ [storage] Skipping database update (local mode)")
            return
        
        try:
            with self.db_connection.cursor() as cursor:
                cursor.execute("""
                    UPDATE insta_content 
                    SET is_extracted = TRUE,
                        is_cropped = %s,
                        frames = %s
                    WHERE code = %s
                """, [cropped, frame_count, code])
                
            logger.info(f"✅ [storage] Marked {code} as processed in database")
            
        except Exception as e:
            logger.error(f"❌ [storage] Failed to mark video as processed: {e}")
            raise StorageError(f"Failed to mark video as processed: {e}")
    
    def record_error(self, code: str, error: Exception) -> None:
        """
        Record processing error in database
        
        Args:
            code: Video code
            error: Error that occurred
        """
        if self.db_connection is None or self.config.local_mode:
            logger.info("⏭️ [storage] Skipping error recording (local mode)")
            return
        
        try:
            with self.db_connection.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO extraction_errors(code, error) 
                    VALUES (%s, %s)
                    ON CONFLICT (code) DO UPDATE SET 
                        error = EXCLUDED.error,
                        created_at = CURRENT_TIMESTAMP
                """, [code, str(error)])
                
            logger.info(f"✅ [storage] Recorded error for {code} in database")
            
        except Exception as e:
            logger.warning(f"Failed to record error in database: {e}")
    
    def get_processing_statistics(self) -> Dict[str, Any]:
        """
        Get processing statistics from database
        
        Returns:
            Dictionary with processing statistics
        """
        if self.db_connection is None or self.config.local_mode:
            return {}
        
        try:
            with self.db_connection.cursor() as cursor:
                # Get extraction statistics
                cursor.execute("""
                    SELECT 
                        COUNT(*) as total_videos,
                        COUNT(CASE WHEN is_extracted = TRUE THEN 1 END) as extracted_videos,
                        COUNT(CASE WHEN is_cropped = TRUE THEN 1 END) as cropped_videos,
                        AVG(frames) as avg_frames,
                        MAX(frames) as max_frames,
                        MIN(frames) as min_frames
                    FROM insta_content
                """)
                
                stats = cursor.fetchone()
                
                # Get error statistics
                cursor.execute("""
                    SELECT COUNT(*) as error_count
                    FROM extraction_errors
                """)
                
                error_stats = cursor.fetchone()
                
                return {
                    "total_videos": stats[0] or 0,
                    "extracted_videos": stats[1] or 0,
                    "cropped_videos": stats[2] or 0,
                    "avg_frames": float(stats[3]) if stats[3] else 0,
                    "max_frames": stats[4] or 0,
                    "min_frames": stats[5] or 0,
                    "error_count": error_stats[0] or 0
                }
                
        except Exception as e:
            logger.error(f"Failed to get processing statistics: {e}")
            return {}
    
    def cleanup(self) -> None:
        """Cleanup storage connections"""
        if self.db_connection:
            try:
                self.db_connection.close()
                logger.info("✅ [storage] Database connection closed")
            except Exception as e:
                logger.warning(f"Failed to close database connection: {e}")
        
        if self.qdrant_client:
            try:
                self.qdrant_client.close()
                logger.info("✅ [storage] Qdrant client closed")
            except Exception as e:
                logger.warning(f"Failed to close Qdrant client: {e}")
    
    def __del__(self):
        """Cleanup when processor is destroyed"""
        self.cleanup()
