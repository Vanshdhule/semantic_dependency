from src.inpainting.semantic_dependency_engine import SemanticDependencyEngine

engine = SemanticDependencyEngine()

result = engine.remove_object(
    image_path="data/raw/sample_pole.jpg",
    object_mask_path="data/masks/semantic_physics_mask.png",
    depth_path="data/depth/depth_map.png",
    out_path="outputs/final_images/semantic_dependency_result.png",
)

print(f"✅ Final result saved to {result}")
