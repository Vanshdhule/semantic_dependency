from src.inpainting.semantic_dependency_engine import SemanticDependencyEngine


def run_pipeline():
    engine = SemanticDependencyEngine()

    engine.remove_object(
        image_path="data/raw/sample_pole.jpg",
        object_mask_path="data/masks/sample_pole_mask.png",
        depth_path="data/depth/sample_pole_depth.png",
        out_path="outputs/final_images/pipeline_result.png",
    )


if __name__ == "__main__":
    run_pipeline()
