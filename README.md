🧠 Semantic Dependency–Aware Image Editing
Understanding Images Beyond Pixels using Vision + Physics + Diffusion
📌 Project Overview

This project demonstrates that AI-based image editing is not merely pixel manipulation, but a process that involves semantic understanding, physical reasoning, and global contextual awareness.

We build a full pipeline that:

Understands objects, shadows, and illumination

Learns semantic dependencies between distant regions

Uses depth and lighting to guide editing

Performs physically consistent object removal

Uses diffusion models to generate realistic results

🎯 Core Idea

Images are not collections of pixels.
They are structured scenes governed by semantics, geometry, and light.

This project proves that:

Removing an object requires removing its shadow

Shadows depend on geometry + light

Diffusion models implicitly learn scene-level reasoning

Attention maps reveal object–shadow dependency

Depth helps enforce physical consistency

🧩 Project Architecture
Input Image
     ↓
Semantic Segmentation (Object + Shadow)
     ↓
Shadow Ownership & Refinement
     ↓
Depth Estimation
     ↓
Semantic + Physics Mask Fusion
     ↓
Diffusion Inpainting
     ↓
Final Realistic Output

📁 Project Structure
semantic_dependency/
│
├── data/
│   ├── raw/                  # Input images
│   ├── masks/                # Object & semantic masks
│   ├── shadows/              # Shadow masks
│   ├── depth/                # Depth maps
│   └── final_images/         # Final output
│
├── src/
│   ├── segmentation/         # SAM, shadow segmentation
│   ├── lighting/             # Depth + illumination
│   ├── inpainting/           # Diffusion + semantics
│   ├── integration/          # Final mask fusion
│   └── pipeline.py           # End-to-end runner
│
├── scripts/                  # Execution helpers
└── outputs/                  # Intermediate outputs

🧠 What This Project Proves
Claim	Verified
Pixels contain semantic meaning	✅
Shadows depend on object geometry	✅
Attention captures long-range relations	✅
Depth improves realism	✅
Diffusion respects scene structure	✅
Object removal requires causal reasoning	✅
🚀 How to Run the Project (IMPORTANT)

Follow this order exactly.

🔹 Phase I — Semantic Mask Generation
1️⃣ Object Segmentation (SAM)
python src/segmentation/object/sam_object_segmentation.py


Creates:

data/masks/object_mask.png

2️⃣ Shadow Detection
python src/segmentation/shadow/shadow_segmentation.py


Creates:

data/shadows/shadow_mask_raw.png

3️⃣ Shadow Refinement
python src/segmentation/shadow/shadow_refinement.py


Creates:

data/shadows/shadow_mask_refined.png

4️⃣ Fuse Object + Shadow Masks
python src/segmentation/fusion/fuse_masks.py


Creates:

data/masks/final_removal_mask.png


✅ Phase I Complete

🔹 Phase II — Depth & Physical Reasoning
5️⃣ Depth Estimation
python src/lighting/visualization/visualize_depth.py


Creates:

data/depth/depth_map.png

6️⃣ Shadow–Depth Consistency
python src/lighting/visualization/visualize_depth_shadow.py


Creates:

data/shadows/owned_shadow.png


✅ Shadow is now physically valid.

🔹 Phase III — Semantic + Physics Mask Fusion
7️⃣ Build Final Editing Mask
python src/integration/masks/semantic_physics_mask.py


Creates:

data/masks/semantic_physics_mask.png


This mask:

Removes object

Removes object shadow

Preserves background shadows

Respects depth

🔹 Phase IV — Diffusion-Based Editing
8️⃣ Run Semantic Dependency Engine
python scripts/run_dependency_engine.py


Creates final output:

outputs/final_images/semantic_dependency_result.png


✅ Final Output Generated

🧪 What the Final Output Demonstrates

✔ Object removed
✔ Shadow removed only where physically valid
✔ Background preserved
✔ Lighting consistent
✔ No artifacts
✔ Scene realism maintained

This proves semantic and physical understanding, not just pixel filling.

🧠 Key Technologies Used

SAM – Object segmentation

ViT – Attention analysis

MiDaS – Depth estimation

Intrinsic decomposition

Diffusion models (Stable Diffusion)

Attention interception

Physics-guided mask fusion

📌 Final Statement

This project demonstrates that modern AI vision systems do not merely manipulate pixels —
they infer relationships, reason about geometry, and generate physically coherent imagery.

It bridges:

Computer Vision

Deep Learning

Graphics

Physics-based reasoning

Generative modeling