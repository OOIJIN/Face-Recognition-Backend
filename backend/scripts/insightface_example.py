"""
Example: Using Insightface for Face Recognition

Insightface provides pretrained ArcFace models that work out of the box.
This is a much better approach than training from scratch.
"""

import cv2
import numpy as np
from insightface.app import FaceAnalysis

def setup_face_recognition():
    """Initialize insightface face recognition model"""
    # Initialize face analysis app
    # This will download pretrained models on first run
    app = FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))
    
    return app

def extract_face_embedding(app, image_path):
    """Extract face embedding from an image"""
    # Read image
    img = cv2.imread(image_path)
    
    # Detect faces and extract embeddings
    faces = app.get(img)
    
    if len(faces) == 0:
        print(f"No face detected in {image_path}")
        return None
    
    # Get the first face's embedding (512-dimensional vector)
    embedding = faces[0].embedding
    
    return embedding

def compare_faces(embedding1, embedding2):
    """Compare two face embeddings using cosine similarity"""
    # Normalize embeddings
    embedding1 = embedding1 / np.linalg.norm(embedding1)
    embedding2 = embedding2 / np.linalg.norm(embedding2)
    
    # Compute cosine similarity
    similarity = np.dot(embedding1, embedding2)
    
    return similarity

def main():
    """Example usage"""
    print("Initializing insightface...")
    app = setup_face_recognition()
    
    # Example: Extract embeddings from two images
    # Replace with your actual image paths
    img1_path = "path/to/person1.jpg"
    img2_path = "path/to/person2.jpg"
    
    print(f"\nExtracting embedding from {img1_path}")
    emb1 = extract_face_embedding(app, img1_path)
    
    print(f"Extracting embedding from {img2_path}")
    emb2 = extract_face_embedding(app, img2_path)
    
    if emb1 is not None and emb2 is not None:
        # Compare faces
        similarity = compare_faces(emb1, emb2)
        print(f"\nSimilarity score: {similarity:.4f}")
        
        # Typical thresholds:
        # > 0.6: Same person (high confidence)
        # 0.4-0.6: Might be same person
        # < 0.4: Different people
        
        if similarity > 0.6:
            print("✓ Same person (high confidence)")
        elif similarity > 0.4:
            print("? Might be same person")
        else:
            print("✗ Different people")

if __name__ == "__main__":
    main()
