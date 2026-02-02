import numpy as np
import insightface
from insightface.app import FaceAnalysis
from scipy.spatial.distance import cdist

class FaceTrackerSystem:
    def __init__(self):
        print("[System] Loading InsightFace (Face Only)...")
        # Initialize with CUDA (GPU) if available, else CPU
        self.app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider'])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        
        # Database: Stores { "User_1": vector_array, ... }
        self.known_vectors = []
        self.known_ids = []
        
        self.next_id = 1
        self.threshold = 1.25  # Cosine Distance Threshold (Lower = Stricter)

    def process_frame(self, frame):
        """
        Detects faces, recognizes them, and returns labeled objects.
        Returns: List of dicts { 'id', 'bbox', 'score' }
        """
        # 1. Detect & Embed (One step)
        faces = self.app.get(frame)
        
        results = []
        
        for face in faces:
            # Filter weak faces
            if face.det_score < 0.5: continue
            
            embedding = face.embedding
            norm_embedding = embedding / np.linalg.norm(embedding)
            
            user_id = self._resolve_identity(norm_embedding)
            
            results.append({
                'id': user_id,
                'bbox': face.bbox.astype(int), # [x1, y1, x2, y2]
                'score': face.det_score
            })
            
        return results

    def _resolve_identity(self, new_vector):
        """Finds the closest match or creates a new ID."""
        if len(self.known_vectors) == 0:
            return self._register_new_user(new_vector)

        # Calculate distances to all known users
        # cdist uses Euclidean distance by default. For normalized vectors:
        # Euclidean Dist = sqrt(2 * (1 - Cosine Sim))
        # 0.0 = Identical, 1.414 = Opposite
        distances = cdist([new_vector], self.known_vectors, metric='euclidean')[0]
        
        min_dist_idx = np.argmin(distances)
        min_dist = distances[min_dist_idx]
        
        if min_dist < self.threshold:
            # Match Found!
            return self.known_ids[min_dist_idx]
        else:
            # New Person
            return self._register_new_user(new_vector)

    def _register_new_user(self, vector):
        new_id = f"User_{self.next_id}"
        self.known_vectors.append(vector)
        self.known_ids.append(new_id)
        self.next_id += 1
        return new_id