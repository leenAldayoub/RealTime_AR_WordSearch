# AI Log
### 1. Video Pipeline and Preprocessing (T1)
- **Asked:** Help write the code for reading frames from a camera, video files, and image folders, and implement image preprocessing and filter comparison experiments.
- **Accepted:** Gaussian filtering and Adaptive Thresholding based on the experimental results.

### 2. Grid Detection and Perspective Correction (T2)
- **Asked:** Help implement grid detection
- **Accepted:** Contour detection, and row and column extraction.
- **Changed:** Improved the rejection of images that do not contain a valid grid and tested them to avoid false detections.

### 3. Letter Recognition and Word Search (T3)
- **Asked:** Help create letter templates, implement template matching.
- **Accepted:** Template matching with confidence scores and the top three candidate letters.
- **Rejected:** Hole-count and aspect-ratio features after experiments showed that they did not improve accuracy. Grayscale templates were also rejected because recognition accuracy decreased.

### 4. Tracking and Robustness (T4)
- **Asked:** Help implement paper tracking using Optical Flow and RANSAC, and handle movement, occlusion, and paper replacement.
- **Accepted:** Optical Flow tracking and voting across multiple frames to stabilize letter recognition.
- **Changed:** Fixed two issues found during testing: grid shifting after movement and incorrect overlay scaling after replacing the paper. The fixes were tested again.
- **Rejected:** A fixed sharpness threshold, because its value varied between scenes. A relative threshold was used instead.

### 5. Augmented Reality Overlay (T5)
- **Asked:** Help implement the word overlay using Inverse Homography and smooth the movement of the drawn lines.
- **Accepted:** Motion smoothing to reduce line jitter, despite a small delay in the overlay.
- **Tested:** The overlay position during paper movement and partial occlusion.

### 6. Final Testing and Verification
- **Asked:** Additional tests using different grid sizes, fonts, and word lists
