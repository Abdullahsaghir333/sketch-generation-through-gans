# CycleGAN — Person Face ↔ Sketch (Unpaired Image-to-Image Translation)

**Name:** ABDULLAH SAGHIR  
**Section:** B  
**Roll #:** 22I-1076  
**Course:** GENAI  
**Instructor:** Dr. AKHTAR JAMIL  

---

## 1. Overview
This project implements a **Cycle-Consistent Generative Adversarial Network (CycleGAN)** to perform **unpaired image-to-image translation** between two visual domains:
- **Face domain (photos):** `photos/`
- **Sketch domain (drawings):** `sketches/`

The goal is to learn two mappings without requiring paired training data:
- **Face → Sketch**
- **Sketch → Face**

CycleGAN is trained using **adversarial loss** (to make outputs realistic in the target domain) and **cycle-consistency loss** (to ensure information is preserved when converting back).

This implementation also includes a **Flask** interface for interactive demonstration of the trained model.

---

## 2. Dataset
### 2.1 Dataset source
**Person Face Sketches** dataset from Kaggle.

### 2.2 Dataset structure
- `photos/` — real face images
- `sketches/` — hand-drawn face sketches

### 2.3 Data characteristics
- **Total images:** ~1,200
- **Resolution:** **256 × 256**
- **Format:** JPG/PNG

---

## 3. Data Preprocessing
The preprocessing pipeline prepares images for CycleGAN training:

1. **Load data from both domains** (`photos/` and `sketches/`) using a custom PyTorch dataset class.
2. **Resize** every image to **256×256**.
3. **Normalize** pixel values to the range **[-1, 1]**.
4. Apply **random transformations** (augmentation) to improve generalization.
5. Split the dataset into **train / validation / test** sets.

Because CycleGAN is **unpaired**, images from each domain are sampled independently during training.

---

## 4. Model Architecture (CycleGAN)
CycleGAN consists of:
- **2 Generators**
- **2 Discriminators**

### 4.1 Generators
Two ResNet-based generators learn bidirectional mappings:

- **Generator G_AB (Face → Sketch)**
- **Generator G_BA (Sketch → Face)**

Each generator includes:
- **Downsampling** (convolutions to extract features)
- **Residual blocks** (learn transformations while preserving structure)
- **Upsampling** (transposed convolutions to reconstruct images)

### 4.2 Discriminators (PatchGAN)
Both discriminators use **PatchGAN**:
- Instead of classifying the entire image as real/fake, PatchGAN predicts realism for **local patches**.
- This improves texture and structural fidelity.

Discriminators:
- **D_A**: distinguishes real vs fake **faces**
- **D_B**: distinguishes real vs fake **sketches**

---

## 5. Training Configuration
### 5.1 Hyperparameters
- **Optimizer:** Adam
- **Learning rate:** 0.0002
- **Beta1:** 0.5
- **Epochs:** 5
- **Batch size:** 4
- **Losses used:** MSELoss, L1Loss
- **Device:** CUDA if available

### 5.2 Loss functions in CycleGAN
CycleGAN uses a combination of losses:

1. **Adversarial loss**
   - Ensures generator outputs look realistic in the target domain.

2. **Cycle-consistency loss**
   - Ensures that translating A→B→A reconstructs the original image:
     - Face → Sketch → Face ≈ original face
     - Sketch → Face → Sketch ≈ original sketch

3. **Identity loss**
   - Helps preserve content when the input already belongs to the target style/domain.
   - Reduces unnecessary changes and improves stability.

### 5.3 Implementation highlights
- **Checkpoint saving** after every epoch
- **Resumable training** for interruptions
- **Loss logging** every ~100 batches for monitoring

---

## 6. Training Workflow (High-level)
1. Initialize generators and discriminators.
2. Sample unpaired batches from both domains.
3. Update discriminators using real images vs generated fake images.
4. Update generators using the combined losses:
   - adversarial loss
   - cycle-consistency loss
   - identity loss
5. Save model checkpoints.

---

## 7. Results & Observations
### 7.1 Training behavior
- **Early epochs (1–2):** outputs tend to be blurry sketches with missing fine details.
- **Later epochs (4–5):** sharper facial outlines and more defined structure.
- **Reconstruction:** translating sketches back to faces becomes smoother, producing more realistic face appearance.

### 7.2 Qualitative expectation
A successful CycleGAN should show:
- realistic sketch structure from face photos
- realistic face structure from sketch inputs
- stable bidirectional reconstructions via cycle consistency

---

## 8. Flask Deployment (User Interface)
A **Flask** application was built to demonstrate the trained model.

### 8.1 What the UI does
- User uploads an image
- System runs translation through CycleGAN
- Outputs are displayed for inspection

### 8.2 Two-step conversion pipeline
The UI performs translation based on the intended direction:
- **Face → Sketch** using **G_AB**
- **Sketch → Face** using **G_BA**

### 8.3 Display features
- Upload form
- Side-by-side visualization (input and translated output)

### 8.4 Public access with Ngrok
To enable easy external testing, the Flask server was exposed using **Ngrok**.

---

## 9. Challenges & Limitations
### 9.1 Challenges faced
- **Limited GPU memory** in free environments (Kaggle/Colab)
- **Artifacts** in generated outputs during early epochs
- **Short training duration** (only 5 epochs) limits fine-detail quality

### 9.2 Possible improvements
- Increase epochs (e.g., up to **100**)
- Add **perceptual loss** to improve texture quality
- Use a larger dataset / higher-resolution inputs

---

## 10. Conclusion
This implementation successfully trained a **CycleGAN** for **unpaired image-to-image translation** between **human faces** and **face sketches**.

The results demonstrate that CycleGAN can learn meaningful domain mappings even without paired data. The included **Flask + Ngrok** interface provides a practical way to test the model interactively.

